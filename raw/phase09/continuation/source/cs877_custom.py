
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
import yaml

from ultralytics.nn.modules import Conv, C2f
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import bbox2dist
from ultralytics.utils.torch_utils import initialize_weights
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import RANK


# ==================================================
# 1. LOCAL DEFORMABLE ATTENTION
# ==================================================

class DAttention(nn.Module):

    def __init__(self, c, heads=4):

        super().__init__()

        assert c % heads == 0

        self.heads = heads
        self.points = 4
        self.dim = c // heads

        self.value = nn.Conv2d(
            c, c, 1, bias=False
        )

        self.offset = nn.Conv2d(
            c, heads * 4 * 2, 1
        )

        self.weight = nn.Conv2d(
            c, heads * 4, 1
        )

        self.project = nn.Conv2d(
            c, c, 1, bias=False
        )

        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)

        # Four distinct neighboring reference points.

        self.register_buffer(
            'base_offsets',
            torch.tensor([
                [-1., 0.],
                [1., 0.],
                [0., -1.],
                [0., 1.]
            ]),
            persistent=False
        )

    def forward(self, x):

        b, c, h, w = x.shape

        g, k, d = (
            self.heads,
            self.points,
            self.dim
        )

        value = self.value(x).reshape(
            b * g, d, h, w
        )

        offset = self.offset(x).reshape(
            b, g, k, 2, h, w
        )

        offset = offset.permute(
            0, 1, 4, 5, 2, 3
        ).tanh() * 2

        offset = offset + self.base_offsets.to(
            offset
        ).view(1, 1, 1, 1, k, 2)

        yy, xx = torch.meshgrid(
            torch.arange(
                h,
                device=x.device,
                dtype=value.dtype
            ),
            torch.arange(
                w,
                device=x.device,
                dtype=value.dtype
            ),
            indexing='ij'
        )

        base = torch.stack((
            (xx + 0.5) * (2 / w) - 1,
            (yy + 0.5) * (2 / h) - 1
        ), dim=-1)

        norm = offset.new_tensor([
            2 / w,
            2 / h
        ])

        grid = (
            base.view(1, 1, h, w, 1, 2)
            + offset * norm
        )

        sampled = F.grid_sample(

            value,

            grid.reshape(
                b * g, h, w * k, 2
            ).to(value.dtype),

            mode='bilinear',

            padding_mode='border',

            align_corners=False

        ).reshape(b, g, d, h, w, k)

        weights = self.weight(x).reshape(
            b, g, k, h, w
        ).softmax(dim=2)

        weights = weights.permute(
            0, 1, 3, 4, 2
        ).unsqueeze(2)

        mixed = (
            sampled * weights
        ).sum(dim=-1).reshape(
            b, c, h, w
        )

        return x + self.project(mixed)


# ==================================================
# 2. C2F WITH DEFORMABLE ATTENTION
# ==================================================

class C2fDAttn(C2f):

    def __init__(self, c1, c2, n):

        super().__init__(
            c1, c2, n, shortcut=True
        )

        self.attention = DAttention(self.c)

    def _merge(self, y):

        for block in self.m:

            y.append(block(y[-1]))

        # Attention on the final bottleneck branch.

        y[-1] = self.attention(y[-1])

        return self.cv2(
            torch.cat(y, dim=1)
        )

    def forward(self, x):

        return self._merge(
            list(
                self.cv1(x).chunk(2, dim=1)
            )
        )

    def forward_split(self, x):

        return self._merge(
            list(
                self.cv1(x).split(
                    (self.c, self.c),
                    dim=1
                )
            )
        )


# ==================================================
# 3. GSCONV
# ==================================================

class GSConv(nn.Module):

    def __init__(self, c1, c2, k=1, s=1, act=True):

        super().__init__()

        assert c2 % 2 == 0

        half = c2 // 2

        self.primary = Conv(
            c1, half, k, s, act=act
        )

        self.cheap = Conv(
            half, half, 5, 1,
            g=half, act=act
        )

    def forward(self, x):

        a = self.primary(x)

        b = self.cheap(a)

        # Interleave ordinary and depthwise channels.

        return torch.stack(
            (a, b),
            dim=2
        ).flatten(1, 2)


# ==================================================
# 4. GS BOTTLENECK
# ==================================================

class GSBottleneck(nn.Module):

    def __init__(self, c):

        super().__init__()

        self.transform = nn.Sequential(

            GSConv(c, c // 2, 1, 1),

            GSConv(
                c // 2, c, 3, 1,
                act=False
            )
        )

        self.residual = Conv(
            c, c, 1, 1, act=False
        )

    def forward(self, x):

        return (
            self.transform(x)
            + self.residual(x)
        )


# ==================================================
# 5. VOVGSCSP SLIM-NECK FUSION
# ==================================================

class VoVGSCSP(nn.Module):

    def __init__(self, c1, c2):

        super().__init__()

        hidden = c2 // 2

        self.process = nn.Sequential(

            Conv(c1, hidden, 1, 1),

            GSBottleneck(hidden)
        )

        self.bypass = Conv(
            c1, hidden, 1, 1
        )

        self.fuse = Conv(
            2 * hidden, c2, 1, 1
        )

    def forward(self, x):

        return self.fuse(
            torch.cat(
                (
                    self.process(x),
                    self.bypass(x)
                ),
                dim=1
            )
        )


# ==================================================
# 6. MPDIOU MATHEMATICAL IMPLEMENTATION
# ==================================================

def mpdiou_loss_xyxy(pred, target, imgsz):

    # Box coordinates and image dimensions
    # must use consistent pixel units.

    p, t = pred.float(), target.float()

    inter_wh = (
        torch.minimum(p[:, 2:], t[:, 2:])
        - torch.maximum(p[:, :2], t[:, :2])
    ).clamp_min(0)

    inter = inter_wh.prod(
        dim=-1,
        keepdim=True
    )

    area_p = (
        p[:, 2:] - p[:, :2]
    ).clamp_min(0).prod(
        dim=-1,
        keepdim=True
    )

    area_t = (
        t[:, 2:] - t[:, :2]
    ).clamp_min(0).prod(
        dim=-1,
        keepdim=True
    )

    union = (
        area_p + area_t - inter
    ).clamp_min(1e-7)

    # Sum of squared distances between
    # corresponding top-left and bottom-right corners.

    corners = (
        p - t
    ).square().sum(
        dim=-1,
        keepdim=True
    )

    denominator = (
        imgsz.float()
        .square()
        .sum()
        .clamp_min(1e-7)
    )

    return (
        1 - inter / union
        + corners / denominator
    )


# ==================================================
# 7. CUSTOM BOUNDING-BOX LOSS
# ==================================================

class MPDIoUBboxLoss(BboxLoss):

    def __init__(self, reg_max=16):

        assert reg_max == 16, (
            'This implementation is for the '
            'verified reg_max=16 head.'
        )

        super().__init__(reg_max)

    def forward(

        self,

        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        imgsz,
        stride

    ):

        fg = fg_mask.nonzero(
            as_tuple=True
        )

        # Handle batches with no foreground objects.

        if fg[0].numel() == 0:

            zero = (
                pred_dist[fg].sum()
                + pred_bboxes[fg].sum()
            )

            return zero, zero

        weight = target_scores[fg].sum(
            -1,
            keepdim=True
        )

        # Convert feature-grid coordinates to pixels
        # using each matched anchor's individual stride.

        s = stride[fg[1]].reshape(
            -1, 1
        ).float()

        pred_px = (
            pred_bboxes[fg].float() * s
        )

        target_px = (
            target_bboxes[fg].float() * s
        )

        localization = mpdiou_loss_xyxy(
            pred_px,
            target_px,
            imgsz
        )

        loss_iou = (
            localization * weight
        ).sum() / target_scores_sum

        # Preserve the original DFL calculation.

        reg = self.dfl_loss.reg_max

        ltrb = bbox2dist(
            anchor_points,
            target_bboxes,
            reg - 1
        )

        dfl = self.dfl_loss(

            pred_dist[fg].reshape(-1, reg),

            ltrb[fg]
        )

        loss_dfl = (
            dfl * weight
        ).sum() / target_scores_sum

        return loss_iou, loss_dfl


# ==================================================
# 8. COMPLETE CUSTOM YOLOV8N
# ==================================================

class CustomDetectionModel(DetectionModel):

    def __init__(self, cfg, ch=3, nc=4, verbose=True):

        cfg = (

            deepcopy(cfg)

            if isinstance(cfg, dict)

            else yaml.safe_load(
                Path(cfg).read_text()
            )
        )

        assert cfg['scale'] == 'n'
        assert nc == 4
        assert ch == 3

        super().__init__(
            cfg,
            ch=ch,
            nc=nc,
            verbose=False
        )

        assert len(self.model) == 23

        assert self.model[-1].nc == 4

        assert self.model[-1].reg_max == 16

        assert self.stride.tolist() == [
            8., 16., 32.
        ]

        # Modifications use the verified baseline
        # layer indices and channel dimensions.

        replacements = {

            4: C2fDAttn(64, 64, 2),

            6: C2fDAttn(128, 128, 2),

            8: C2fDAttn(256, 256, 1),

            12: VoVGSCSP(384, 128),

            15: VoVGSCSP(192, 64),

            16: GSConv(64, 64, 3, 2),

            18: VoVGSCSP(192, 128),

            19: GSConv(128, 128, 3, 2),

            21: VoVGSCSP(384, 256)
        }

        for i, new in replacements.items():

            old = self.model[i]

            assert type(old) is (
                Conv if i in (16, 19) else C2f
            )

            # Preserve the original graph routing.

            new.i, new.f = old.i, old.f

            new.type = type(new).__name__

            new.np = sum(
                p.numel()
                for p in new.parameters()
            )

            initialize_weights(new)

            self.model[i] = new

        self.yaml['cs877_variant'] = (
            'local_deformable_slim_neck_mpdiou_v1'
        )

        self.yaml['cs877_replaced_layers'] = {

            str(i): type(m).__name__

            for i, m in replacements.items()
        }

        if verbose:

            print(
                'CS877 custom replacements:',
                self.yaml['cs877_replaced_layers']
            )

    def init_criterion(self):

        criterion = v8DetectionLoss(self)

        criterion.bbox_loss = MPDIoUBboxLoss(
            self.model[-1].reg_max
        ).to(
            next(self.parameters()).device
        )

        return criterion


# ==================================================
# 9. CUSTOM TRAINER
# ==================================================

class CustomDetectionTrainer(DetectionTrainer):

    def get_model(
        self,
        cfg=None,
        weights=None,
        verbose=True
    ):

        if weights is not None:

            raise RuntimeError(
                'Fresh comparison only: unexpected '
                'checkpoint initialization.'
            )

        return self.set_model_names_for_load(

            CustomDetectionModel(

                cfg,

                nc=self.data['nc'],

                ch=self.data['channels'],

                verbose=verbose and RANK == -1
            )
        )

