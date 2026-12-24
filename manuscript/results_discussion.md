# Accuracy-Cost Trade-offs in Paper-Inspired YOLOv8n Road Damage Detection: A Matched Multi-Seed Evaluation

MUHAMMAD HUZAIFA

School of Electrical Engineering and Computer Science, National University of Sciences and Technology (NUST), Islamabad, Pakistan

## I.  RESULTS AND DISCUSSION

### A. EVALUATION SCOPE AND DATA QUALITY

This study builds upon Jiang's research on road damage detection [1]. YOLOv8n was modified by incorporating a locally implemented deformable attention mechanism into selected backbone blocks, introducing GSConv and VoVGSCSP in the neck, and replacing the CIoU component of the bounding-box regression loss with MPDIoU. The aim was to determine whether these modifications could improve detection performance while reducing computational cost. The modified model was compared with standard YOLOv8n under the same training conditions. Since the author's original code was unavailable, the implementation followed the approach described in the paper wherever sufficient details were provided. Therefore, this work is a paper-inspired implementation rather than an exact reproduction.

Jiang [1] used RDD2022 [2], so we chose data derived from RDD2022 to stay close to the paper. However, we could not obtain the author's exact image selection or split. Since the official country archives could not be accessed from the experimental environment, we used a third-party YOLO-format conversion of RDD2022 on Kaggle [3] containing 38,385 images and corresponding label files. This is different from the complete official release of 47,420 images, which also includes the unannotated challenge test images. This dataset used five raw class IDs, whereas the research paper focused on four damage categories. Therefore, the annotations and class IDs had to be checked before splitting the dataset. Comparing the raw annotation counts for each country and camera subset with the published RDD2022 statistics supported the mapping of raw IDs 0, 1, 2 and 4 to longitudinal cracks, transverse cracks, alligator cracks and potholes, respectively. The counts matched exactly for these four classes before invalid-label filtering, although this does not verify the correctness of every individual annotation. The pothole ID was then remapped from 4 to 3 to maintain four consecutive class IDs. This step was important to ensure that the same class mapping was used for training, validation and testing.

Before finalizing the dataset, we reviewed a sample of 20 images selected randomly within raw classes to assess image and annotation quality. Some annotations appeared reasonable, although other road damages were difficult to identify even with the bounding boxes displayed. This was a small visual check rather than a complete review of the dataset. As the study focused on four damage categories, raw class ID 3 was not required. Its bounding boxes were removed from images containing target damage categories, while images containing only that class were excluded. However, images with originally empty annotations were retained as negative examples. These images were intended to help the model learn the road environment and background, rather than treating every image as containing road damage. Empty annotations do not guarantee that the images are completely free of damage. No manual reannotation of the dataset was performed.

The original dataset contained a large number of images, so a smaller subset of 12,000 images was selected to reduce computational cost and obtain results within the available time. It included 4,000 images from Japan, 3,000 from India, 1,500 from the Czech Republic, 2,000 from the United States and 1,500 from China_MotorBike. Selecting images from different countries retained a range of road conditions within a manageable dataset. Norway was not included to keep the subset manageable, and the China_Drone images were excluded to avoid mixing a distinct aerial camera viewpoint into the selected road-level images [2]. The training, validation and test sets followed the 70:10:20 split mentioned in the research paper [1], resulting in 8,400 training, 1,200 validation and 2,400 test images. This was one of the experimental settings that could be kept close to the paper, even though the exact data were different. Having a separate test set was important because it allowed the six selected checkpoints to be evaluated on images that were not used for training or checkpoint selection in the new matched experiment. This was an internal held-out test from the same source dataset, not an external validation dataset.

When splitting the dataset, it was important to check for duplicate images. If the same or very similar images appeared in both training and testing, the model might perform better during evaluation simply because it had already seen similar examples. This is a risk of data leakage and could lead to an overly optimistic estimate of performance. To reduce this risk, images within each country were grouped by consecutive filename-number blocks of 50, and each block was assigned to only one partition using a fixed split seed of 2026. Exact duplicates were screened using SHA-256, while perceptual difference hashing was used to screen for visually similar images across partitions. The final audit found no byte-identical images, no shared filename blocks and no cross-split difference-hash pairs at a Hamming distance of three bits or less. All six models used the same frozen training and validation partitions and were later evaluated on the same held-out test set, making the comparison fairer. However, these checks cannot confirm that every image came from a different road location, since verified route or scene identifiers were unavailable.

**TABLE I.  FROZEN DATASET COMPOSITION**

| Count | Train | Val. | Test |
| --- | --- | --- | --- |
| Images | 8400 | 1200 | 2400 |
| Negative images | 2128 | 298 | 558 |
| D00 | 5459 | 809 | 1552 |
| D10 | 3031 | 426 | 780 |
| D20 | 3228 | 455 | 917 |
| D40 | 1922 | 298 | 575 |
| Boxes | 13640 | 1988 | 3824 |

D00–D40 entries count target bounding boxes; negatives are images with originally empty labels. The audited preparation also reserved 20 reviewed images and excluded one invalid-label image.

Table I shows that the number of annotated damage instances is different for each class. The training, validation and test sets contain 13,640, 1,988 and 3,824 bounding boxes, respectively. The 8,400 training images contain 13,640 bounding boxes because a single image can contain several instances of road damage, whether from the same class or from different classes. Longitudinal cracks are the most represented class, with 5,459 training boxes, accounting for approximately 40.0% of all training boxes. Potholes are the least represented class, with 1,922 boxes, accounting for approximately 14.1%. This creates a class imbalance, as the model is exposed to more annotated examples of longitudinal cracks than potholes. Such differences may affect the detection performance of individual classes, although the number of annotations alone does not explain the model's performance. The detection results were therefore also examined separately for each damage category.

The Baseline model was standard YOLOv8n with a four-class detection head, standard C2f blocks and convolutions, and CIoU as the overlap-based component of the bounding-box regression loss. In the Custom model, C2f blocks at backbone layers 4, 6 and 8 were replaced with C2fDAttn blocks incorporating our locally implemented deformable attention. This modification was intended to help the model focus on irregular features such as cracks and other road damages. In the neck, GSConv replaced the standard downsampling convolutions at layers 16 and 19, while VoVGSCSP replaced the C2f fusion blocks at layers 12, 15, 18 and 21 [4]. The aim was to reduce model complexity while retaining useful features. MPDIoU replaced CIoU to improve bounding-box localization by considering both overlap and the distances between corresponding box corners [5]. The classification loss, distribution focal loss and four detection classes remained unchanged. Keeping the same detection task and matching the training conditions made it possible to compare the two models fairly while retaining the main design ideas of the paper [1]. All modifications were tested together, so the comparison does not establish the independent contribution of each component.

Both models were trained from scratch using randomly initialized weights so that the comparison would not be influenced by differences in pretrained weight transfer. A fixed budget of 25 epochs was selected to observe the behaviour of each model while keeping the six training runs within the available GPU time. Each model was trained three times using seeds 0, 42 and 123 to examine how consistent the results were across different random initializations and training randomness. To stay close to the paper [1], both models used a batch size of 32, an initial learning rate of 0.01 and a cosine learning-rate schedule, in addition to the 70:10:20 data split. The input image size was 640 pixels, and SGD was used with momentum of 0.937, weight decay of 0.0005 and a three-epoch warm-up. Both models used the same augmentation settings, with mosaic disabled for the last ten epochs. All six runs were performed on a single NVIDIA Tesla T4 per run using Ultralytics 8.4.219 and PyTorch 2.11.0+cu130. Keeping these settings consistent allowed a matched comparison of the Baseline and Custom models without changing the training protocol between them.

Before starting the full training runs, we performed small tests to verify the model architecture, parameter counts and synthetic forward and backward passes on the CPU. It was important to check that the custom modules and MPDIoU loss were active in the actual model and trainer, since training a model without the intended modifications would not provide a valid comparison. A further trial was conducted on the GPU using 64 training and 64 validation images. In the initial mixed-precision trial, no successful optimizer updates were recorded at the default AMP starting scale. After reducing the initial scale to 128 for both models, the repeated trial confirmed actual optimizer updates and changes in the model weights. The custom attention modules also received finite, nonzero gradients, and both saved checkpoints could be reloaded successfully. These preliminary checks helped identify implementation and training issues before the full experiments, minimizing unnecessary GPU use. The final training audits recorded 6,575 successful optimizer updates in each of the six main runs. These checks confirmed that the tested training pipeline was functioning; they were not themselves evidence of improved detection accuracy.

For each of the six training runs, the best checkpoint was selected according to validation mAP50–95 rather than test performance. This allowed the choice of checkpoint to be made without using the held-out test set. Once the six checkpoints were fixed, they were evaluated on the same 2,400 test images containing 3,824 annotated damage instances to allow a direct comparison. The evaluation settings were kept identical, using an image size of 640 pixels, rectangular batches of 64, FP16 inference, a confidence threshold of 0.001 for retaining candidate detections, an NMS IoU threshold of 0.7 and a maximum of 300 detections per image. Precision, recall, mAP50 and mAP50–95 were recorded to obtain a better understanding of model performance rather than relying on a single metric. Precision measures the proportion of reported detections that are correct, while recall measures the proportion of annotated damages that are detected, at the framework-selected operating point. Average precision (AP) summarizes the precision–recall curve. mAP50 averages AP across classes at an IoU threshold of 0.50, whereas mAP50–95 averages AP across classes and IoU thresholds from 0.50 to 0.95 in steps of 0.05. The mean and sample standard deviation were calculated across the three seeds for each model. This helps show both the average performance and how much the results varied between runs.

### B. PRIMARY HELD-OUT ACCURACY AND SEED VARIATION

**TABLE II.  HELD-OUT PERFORMANCE (THREE SEEDS)**

| Metric (%) | Baseline | Custom | Δ (pp) |
| --- | --- | --- | --- |
| Precision | 46.86 ± 0.41 | 46.84 ± 1.04 | -0.02 |
| Recall | 40.18 ± 0.62 | 41.34 ± 0.12 | 1.16 |
| mAP50 | 39.31 ± 0.62 | 40.31 ± 0.58 | 1.00 |
| mAP50–95 | 16.65 ± 0.21 | 17.56 ± 0.16 | 0.91 |

RDD2022-CS877 held-out set (2,400 images); mean ± sample SD, higher is better. Δ uses unrounded means.

From Table II, the Custom model performed slightly better than the Baseline on the held-out test set after 25 epochs. Although the mean precision was marginally lower, changing from 46.86% to 46.84%, the remaining three metrics improved. Recall increased from 40.18% to 41.34%, indicating that the Custom model detected a greater proportion of the annotated damage instances at the framework-selected operating point. The mean mAP50 increased from 39.31% to 40.31%, and the mean mAP50–95 increased from 16.65% to 17.56%. These improvements represent gains of 1.00 and 0.91 percentage points, respectively. The improvement in mAP50–95 is particularly relevant because it evaluates detection performance across progressively stricter bounding-box overlap thresholds and was the metric used for checkpoint selection. In absolute terms, these gains are modest but encouraging considering the limited training budget. Longer training might improve the performance of both models, but the 25-epoch results alone do not establish that the Custom model would achieve a larger advantage with more epochs. The effect of a longer training budget is examined separately using the exploratory training-budget and fine-tuning validation results.

Looking at the results of the individual seeds provides a clearer picture of the improvement. The Custom model achieved a higher mAP50 than the Baseline at each of the three seeds, with gains of 0.07, 0.79 and 2.13 percentage points at seeds 0, 42 and 123, respectively. The corresponding improvements in mAP50–95 were 0.73, 0.81 and 1.18 percentage points. This shows that the improvement was not limited to a single favourable run, although the mAP50 result at seed 0 was almost a tie. The sample standard deviation of the paired improvements was 1.05 percentage points for mAP50 and 0.24 for mAP50–95, suggesting that the gain in the latter was more consistent across the observed seeds. The Custom model also had lower variation in recall and both AP metrics, but its precision varied more, with a sample standard deviation of 1.04 compared with 0.41 for the Baseline. These results are encouraging, but three seeds are not sufficient to establish that the Custom model will always perform better or to claim statistical significance.

It is encouraging that the Custom model achieved higher mean AP values on both the validation and held-out test sets. On validation, its mean mAP50 was 40.69% compared with 38.92% for the Baseline, while mAP50–95 was 18.08% compared with 16.81%. The improvement was smaller on the held-out test set, which is important when interpreting the results. Validation was used to select the best checkpoints, whereas the six selected models were evaluated on the test set only after checkpoint selection. Therefore, the held-out results provide a more appropriate basis for the final comparison than the validation scores alone. Although the model was trained using images from several countries, this does not confirm that it will perform equally well on roads in Pakistan, where road surfaces, traffic conditions and image-capture conditions may differ. The test set comes from the same selected dataset, and generalization to a new country or camera domain would require a separate external evaluation.

Deformable attention was introduced to help the model detect irregular shapes, since road cracks are not always straight or uniform [1]. By learning sampling locations and weights, the attention mechanism can adapt to different feature patterns. MPDIoU was used to improve bounding-box localization by accounting for distances between the corners of the predicted and annotated boxes as well as their overlap [5]. These could be reasons for the higher AP results of the Custom model. However, all modifications were introduced together, and without separate ablation experiments it is not possible to determine how much each component contributed to the improvement. Both models also achieved considerably lower mAP50–95 than mAP50, which reflects the challenge of meeting stricter overlap requirements. Road cracks can be long, thin or irregular, making them difficult to represent accurately using rectangular bounding boxes. A predicted box might include undamaged regions or miss part of an annotated damage region, and even a small shift in a narrow bounding box can affect its IoU. This provides a possible explanation for localization difficulties, rather than a verified diagnosis of every detection error. The bounding-box detector identifies damage regions; it does not directly measure the physical size or severity of the damage.

### C. COMPUTATIONAL COST AND MODEL EFFICIENCY

**TABLE III.  MATCHED COMPUTATIONAL COST**

| Measure | Baseline | Custom | Δ (%) |
| --- | --- | --- | --- |
| Parameters (M) | 3.011628 | 2.559060 | -15.03 |
| Train time (min) | 31.15 ± 0.18 | 33.69 ± 0.04 | 8.15 |
| Peak reserved (GiB) | 4.77 ± 0.00 | 5.01 ± 0.02 | 5.08 |
| Inference (ms/image) | 2.48 ± 0.10 | 2.82 ± 0.08 | 13.89 |

Matched 25-epoch runs and held-out inference on Tesla T4. Mean ± sample SD except exact parameters; lower costs are better.

Table III shows that the Custom model achieved improved detection performance with fewer parameters, but it was not faster than the Baseline. The number of parameters was reduced from 3,011,628 to 2,559,060, a reduction of 452,568 parameters or approximately 15.03%. However, the average training time for 25 epochs increased from 31.15 minutes to 33.69 minutes, an increase of 8.15%. The average peak reserved GPU memory also increased from 4.77 GiB to 5.01 GiB, while the average batched inference time increased from 2.48 ms to 2.82 ms per image. The six training runs took approximately 3.24 hours in total, excluding setup, dataset preparation and recovery. Therefore, the efficiency objective was only partly achieved: the resulting network had fewer learned parameters and modestly better AP, but required more time and reserved GPU memory in our measured environment. If detection performance is the main priority in an application, the modest increase in running time may be acceptable, provided that the device and timing requirements can still be met. These results should be considered an accuracy-cost trade-off rather than an improvement in every aspect of computational efficiency.

A reduction in parameter count does not necessarily reduce execution time, since the cost of running a model also depends on its mathematical operations and memory access. For example, the additional spatial sampling operations used in deformable attention could contribute to the higher running time of the Custom model. However, the cost of individual operations was not profiled in this study, so this is a possible explanation rather than a confirmed cause. Fewer parameters may be advantageous in applications where model weight storage is limited, while the Baseline would be preferable if faster execution were the main requirement under the measured GPU conditions. The Custom model achieved higher mean AP and may be preferable when that improvement is more important. The recorded inference times describe batched model forward passes on a Tesla T4 rather than the complete time required to process and display predictions. The results therefore describe the trade-off under our experimental conditions, and do not establish end-to-end efficiency in a different deployment environment.

### D. CLASS-WISE PERFORMANCE AND FAILURE PATTERNS

**TABLE IV.  CLASS-WISE HELD-OUT AP (%)**

| Class/metric | Baseline | Custom | Δ (pp) |
| --- | --- | --- | --- |
| D00 AP50 | 45.68 ± 0.85 | 47.37 ± 1.08 | 1.69 |
| D00 AP50–95 | 20.46 ± 0.37 | 21.62 ± 0.53 | 1.15 |
| D10 AP50 | 37.99 ± 0.99 | 39.45 ± 0.47 | 1.46 |
| D10 AP50–95 | 13.67 ± 0.52 | 15.09 ± 0.37 | 1.42 |
| D20 AP50 | 53.05 ± 0.78 | 54.45 ± 0.92 | 1.41 |
| D20 AP50–95 | 25.04 ± 0.12 | 26.48 ± 0.12 | 1.44 |
| D40 AP50 | 20.53 ± 0.04 | 19.97 ± 1.20 | -0.57 |
| D40 AP50–95 | 7.42 ± 0.02 | 7.03 ± 0.46 | -0.38 |

Same 2,400-image holdout. Mean ± sample SD (seeds 0, 42, 123); higher AP is better.

Table IV shows that the Custom model improved the AP50 results for longitudinal, transverse and alligator cracks, but not for potholes. Longitudinal cracks had the largest AP50 improvement of 1.69 percentage points, followed by transverse cracks and alligator cracks, with improvements of 1.46 and 1.41 percentage points, respectively. Alligator cracks had the highest absolute AP50 in both models, increasing from 53.05% to 54.45% in the Custom model. The same overall pattern was observed for AP50–95, with improvements in all three crack categories but a decrease for potholes. Pothole AP50 decreased from 20.53% to 19.97%, and its AP50–95 decreased from 7.42% to 7.03%. As noted in Table I, potholes were the least represented class, with only 1,922 bounding boxes in the training set compared with 5,459 for longitudinal cracks. This class imbalance could be one of the factors contributing to the comparatively poor pothole detection performance. However, since class distribution was not experimentally varied, it cannot be established as the main cause. Fig. 1 shows the class-wise differences across the three matched seeds.

![Figure 1](../generated/fig1_class_deltas.png)

**Figure 1.** Custom-minus-Baseline test AP by class; bars show three-seed mean differences and open circles represent the matched seed differences. Positive values favor Custom.

Potholes may be more difficult to detect because they differ in shape, appearance and size. Shadows, patches and changes in road surface conditions may also make their boundaries difficult to distinguish, although individual detection errors were not systematically examined to confirm these explanations. The Custom model showed greater seed-to-seed variation in pothole AP50, with a standard deviation of 1.20 percentage points compared with 0.04 for the Baseline. The weaker results for this particular class remain an important limitation even though the overall AP improved. Future research could include more diverse annotated pothole instances in the training data and examine whether better class coverage improves detection. Longer training is another possible direction, since the separate 50-epoch experiment showed better overall validation AP for both models. The aggregate 25- and 50-epoch results alone do not establish whether pothole detection improved. The separate fine-tuning comparison in Section I-E examines later class-wise validation changes, but it does not establish an improvement on the held-out test set. Considering the current recall and AP results, the detector needs further improvement and evaluation before it could be relied upon for fully automated road inspections. At this stage, it may be more suitable for identifying candidate damage regions for human review.

### E. SENSITIVITY TO TRAINING BUDGET

**TABLE V.  SEED 0 VALIDATION BUDGET COMPARISON**

| Measure | Base 25 | Base 50 | Cust. 25 | Cust. 50 |
| --- | --- | --- | --- | --- |
| P (%) | 47.84 | 49.97 | 48.10 | 51.39 |
| R (%) | 39.23 | 45.06 | 39.09 | 45.64 |
| AP50 (%) | 39.58 | 45.46 | 40.46 | 46.66 |
| AP50–95 (%) | 17.12 | 20.67 | 18.02 | 21.91 |
| Minutes | 31.30 | 61.88 | 33.65 | 66.83 |

Same 1,200-image validation set; no test. Higher P, R and AP are better; minutes measure cost.

To investigate whether a longer training period could improve detection performance, an additional matched pair of runs was conducted at seed 0 using a 50-epoch training budget. Both the Baseline and Custom models were trained again from random initialization rather than continuing the original 25-epoch checkpoints. As shown in Table V, increasing the training budget improved validation AP for both models. The baseline mAP50 increased from 39.58% to 45.46% and mAP50–95 from 17.12% to 20.67%, while the Custom model increased from 40.46% to 46.66% and from 18.02% to 21.91%, respectively. This corresponds to mAP50 gains of 5.88 and 6.21 percentage points for the Baseline and Custom model. The Custom model maintained its advantage at the 50-epoch budget, with mAP50 and mAP50–95 exceeding the Baseline by approximately 1.20 and 1.25 percentage points. These are notable numerical improvements in validation performance, although they do not establish statistical significance or performance on the held-out test set at 50 epochs.

Fig. 2 shows how the validation AP of both models developed over the two training budgets. Despite some fluctuations, the curves show improvements over the longer runs. Training time increased from 31.30 to 61.88 minutes for the Baseline and from 33.65 to 66.83 minutes for the Custom model. The additional time was worthwhile for this exploratory comparison because it showed that 25 epochs did not capture the best validation performance achieved under the tested training schedules. However, this is not evidence that further increases in the number of epochs will necessarily improve performance, as validation scores can plateau or decline even when training continues. Monitoring validation performance over several epochs could help identify when further training is no longer useful under the selected training settings. If improvement stops for a sustained period, the checkpoint with the best validation performance can be retained rather than spending additional time on training. The 50-epoch experiment also used a longer cosine learning-rate schedule and a different point at which mosaic augmentation was disabled, so its results cannot be attributed solely to 25 additional epochs. Since the longer experiment used only one seed and did not evaluate the held-out test set, the original three-seed, 25-epoch test results remain the primary findings. The longer runs provide additional evidence about the relationship between the training budget, validation performance and measured training time.

![Figure 2](../generated/fig2_learning_curves.png)

**Figure 2.** Validation mAP learning curves for independent 25- and 50-epoch training schedules at seed 0. Dashed lines: 25 epochs; solid lines: 50 epochs. No test scores are plotted.

The Custom model was then trained for another 50 epochs, starting from the best checkpoint of its original 50-epoch run (seed 0). A fresh SGD optimizer with an initial learning rate of 0.001 was used, and mosaic augmentation was disabled. Both saved checkpoints were evaluated on the same 1,200 validation images using identical evaluation settings: a 640-pixel input, rectangular batches of 64, confidence threshold of 0.001, NMS IoU threshold of 0.7 and a maximum of 300 detections per image. Table VI shows the paired validation results. After fine-tuning, precision increased from 51.35% to 55.54%, recall from 45.09% to 46.90%, mAP50 from 46.67% to 49.05%, and mAP50–95 from 21.92% to 23.58%. These improvements were achieved without changing the model architecture or parameter count, although fine-tuning required approximately 67 additional minutes. The results suggest that the Custom model still benefited from further training under the selected settings. However, this experiment was conducted using one random seed and did not evaluate the held-out test set or include a baseline fine-tuning run. It therefore provides additional evidence of the Custom model's validation performance rather than a new matched comparison or an estimate of its test performance.

**TABLE VI.  CUSTOM MODEL FINE-TUNING (SEED 0)**

| Metric (%) | Original 50 | 50 + 50 | Δ (pp) |
| --- | --- | --- | --- |
| Precision | 51.35 | 55.54 | +4.19 |
| Recall | 45.09 | 46.90 | +1.81 |
| mAP50 | 46.67 | 49.05 | +2.38 |
| mAP50–95 | 21.92 | 23.58 | +1.66 |

Paired standalone evaluation on 1,200 validation images; higher is better. Δ uses unrounded metrics. No test evaluation.

All four damage categories also improved on validation after fine-tuning. At IoU 0.50, AP increased from 53.4% to 57.2% for longitudinal cracks, from 43.7% to 44.8% for transverse cracks, from 61.0% to 61.9% for alligator cracks, and from 28.5% to 32.3% for potholes. Potholes remained the weakest class. These class-wise values are rounded to one decimal place and relate only to this validation experiment. The observed gain for potholes does not reverse the negative test finding in Table IV, since the fine-tuned checkpoint was not evaluated on that test set.

### F. RELATION TO RECENT LITERATURE

**TABLE VII.  PUBLISHED CONTEXTUAL COMPARISONS**

| Study | Variant | AP50 (%) | AP50–95 (%) |
| --- | --- | --- | --- |
| Jiang (2024) | Modified | 61.80 → 65.70 | 32.30 → 34.80 |
| Zeng and Zhong (2024) | YOLOv8-PD | 69.20 → 70.60 | 38.00 → 39.50 |
| Cui et al. (2025) | ACD-YOLOv8 | 86.50 → 87.40 | 56.50 → 58.10 |

Published baseline → modified AP (higher is better); different RDD2022 subsets, not our holdout.

Jiang [1] reported mAP50 of 61.8% for standard YOLOv8n and 65.7% for the improved model; the corresponding mAP50–95 values were 32.3% and 34.8%. The paper describes a different test selection and a longer training schedule. Without the original implementation, the precise attention design and training conditions could not be matched.

Zeng and Zhong [6] proposed YOLOv8-PD on a 10,000-image RDD2022 subset. Their reported AP improvements are shown in Table VII. Their model improved pothole AP50, unlike our Custom model in the matched held-out comparison. This highlights the value of examining damage categories separately rather than assuming that an overall mAP gain applies to every category.

Cui et al. [7] based ACD-YOLOv8 on YOLOv8s and used a different image selection and class definition, including drone imagery. They reported fewer parameters but a lower frame rate, a trade-off similar to the one observed here. Neither recent method was retrained on our frozen subset; the literature figures are contextual, not a common-test benchmark.

A similarity between our results and the studies in Table VII is that the modified models achieved higher mAP scores than their respective baselines. In our study, the mean test mAP50 increased from 39.31% to 40.31%, which is a modest improvement. Although the absolute scores reported in the other studies are higher, they are not directly comparable with our scores because the dataset composition, training budgets and other experimental conditions differ. The evaluation settings, including the IoU thresholds used to define AP, must also be considered when comparing reported metrics. Our results are consistent with the broader idea that modifications to YOLOv8 can improve road damage detection under particular experimental conditions. However, they do not establish that our model is better than the published models or that the results of the original paper have been reproduced.

### G. CONTRIBUTION, LIMITATIONS AND PRACTICAL IMPLICATIONS

The contribution of this study is an independently implemented and evaluated paper-inspired model. We modified standard YOLOv8n and trained the model with the custom modules and loss function. Comparing both models under the same training conditions across three random seeds and evaluating them on a separate held-out test set provided a better understanding of how the combined modifications affected detection performance. The Custom model achieved modest improvements in mean recall, mAP50 and mAP50–95 while reducing the number of parameters by approximately 15%. However, the training and inference times were slightly higher than those of the Baseline. The comparison therefore provides evidence of both the benefits and the limitations of our implementation. The contribution is not a completely new detection algorithm, but an implementation and evaluation of the paper-inspired approach on a documented dataset split under a limited computational budget. Tables II–IV document this trade-off and the drop in pothole AP that would be hidden by reporting only mAP. Tables V and VI also show the improvements obtained with the longer training schedules on validation data.

One limitation of this study is that the original author's code and exact experimental setup were unavailable, preventing an exact reproduction. Limited computational resources also prevented us from repeating the 50-epoch experiment across all three random seeds. The subsequent 50-epoch fine-tuning experiment was conducted only for the Custom model at seed 0 and evaluated on the validation set. Another limitation is the imbalance between damage categories. Classes with fewer annotated examples, such as potholes, may be harder for the model to learn. Some damages were also difficult to identify during the annotation review, which highlights the possible effect of annotation quality on training and evaluation. Although we checked for duplicate images and screened for similar images across the dataset splits, complete scene-level separation could not be guaranteed. The CUDA nondeterminism warning for grid-sampling backward operations during Custom model training further limits exact repeatability. Since the custom modules were evaluated together, we cannot determine the separate contribution of each modification. Finally, the results are based on a held-out subset of our selected dataset rather than an external dataset. The model's performance under different road and environmental conditions, including roads in Pakistan, therefore remains unverified.

Further investigation of the training budget would be worthwhile, considering the validation improvements observed in the 50-epoch experiment and the subsequent fine-tuning of the Custom model. Longer training should be accompanied by monitoring validation performance to determine whether the additional computational time is worthwhile. A better-balanced training dataset with more annotated examples of underrepresented damage types, particularly potholes, could also help improve detection performance. Further experiments could examine the individual contributions of the deformable attention mechanism, the modified neck and MPDIoU loss by testing controlled combinations under the same training and evaluation conditions. This would help explain which modifications are useful and whether their benefits justify their computational costs. Another direction would be to evaluate the trained model on an independent, annotated dataset of road images from Pakistan. As the current dataset does not represent Pakistani roads, an external evaluation would provide a better understanding of the model's usefulness under local road conditions.

Overall, the results support further investigation of the paper-inspired YOLOv8n modifications. The Custom model improved mean AP on the held-out test set with fewer learned parameters, but required more computation time in the measured environment. Longer training and fine-tuning improved validation performance without changing the network architecture. These results do not establish that the Custom model is superior for every class or deployment setting.

## REFERENCES

[1] Y. Jiang, “Road damage detection and classification using deep neural networks,” Discover Applied Sciences, vol. 6, Art. no. 421, 2024, doi: 10.1007/s42452-024-06129-0.

[2] D. Arya et al., “RDD2022: A multi-national image dataset for automatic road damage detection,” Geoscience Data Journal, vol. 11, no. 4, pp. 846–862, 2024, doi: 10.1002/gdj3.260. Dataset: doi: 10.6084/m9.figshare.21431547.v1.

[3] A. Abdelmenam, “RDD 2022,” Kaggle dataset. [Online]. Available: https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022. Accessed: Dec. 21, 2026.

[4] H. Li et al., “Slim-neck by GSConv: A lightweight-design for real-time detector architectures,” arXiv:2206.02424, 2022.

[5] S. Ma and Y. Xu, “MPDIoU: A loss for efficient and accurate bounding box regression,” arXiv:2307.07662, 2023.

[6] J. Zeng and H. Zhong, “YOLOv8-PD: An improved road damage detection algorithm based on YOLOv8n model,” Scientific Reports, vol. 14, Art. no. 12052, 2024, doi: 10.1038/s41598-024-62933-z.

[7] Z. Cui, Y. Xu, X. Jin, and Y. Li, “An improved lightweight model for defect detection on paths in images,” Applied Sciences, vol. 15, no. 13, Art. no. 7014, 2025, doi: 10.3390/app15137014.
