# CS877 — Road-damage detection: matched evaluation
**Muhammad Huzaifa (581145), NUST SEECS.** Course deliverable 3. The paper-inspired architecture is an independent implementation motivated by Jiang (2024), DOI 10.1007/s42452-024-06129-0; no exact replication, external-test performance or publication is claimed.

## Regenerate the report evidence (CPU only)
Python 3.11+ recommended. From the repository root:
```bash
python -m pip install -r requirements-analysis.txt
python scripts/regenerate.py
```
This single command verifies the frozen manifest, checkpoint linkage, all six matched-detection arrays against the recorded per-class and aggregate metrics (absolute tolerance 1e-10), and produces the following artifacts. No GPU, images, weights, downloads, training or inference needed for this numerical regeneration. The saved matching arrays are post-inference data, not raw boxes; matching itself is not repeated.

| Manuscript item | Regenerated file |
|---|---|
| Table I: Dataset | generated/table_I_dataset.csv |
| Table II: Held-out performance | generated/table_II_heldout.csv |
| Table III: Resource cost | generated/table_III_cost.csv |
| Table IV: Per-class test metrics | generated/table_IV_class.csv |
| Fig. 1: Matched class differences | generated/fig1_class_deltas.png |
| Table V: 25 vs 50 epoch validation | generated/table_V_budget.csv |
| Fig. 2: Validation learning curves | generated/fig2_learning_curves.png |
| Table VI: Additional 50-epoch fine-tuning (paired validation) | generated/table_VI_finetune.csv |
| Table VII: Literature context | generated/table_VII_literature.csv |
| Numeric statements in prose | generated/prose_numeric_evidence.json, test_by_seed.csv, paired_deltas.csv, dataset_country_counts.csv |
| Metric agreement checks | generated/metric_recomputation_check.csv |

The tables present mean ± sample SD over three seeds except exact parameter counts and the exploratory single-seed analysis. Percentages are scaled from raw fractions, and percentage-point changes use unrounded means. Table VI uses original paired-validation JSON aggregate metrics and checks their checkpoint linkage; raw matching arrays were not saved for Phase09, so AP is not independently recomputed for this exploratory stage. Table VII is regenerated from transcribed published values with DOI and table locators in raw/literature_context.csv, not reproduced model runs. All seven CSVs follow the manuscript table layout. Table III displays exact parameter counts in millions; Table VII displays baseline → modified values. The report is in manuscript/ (editable Word and LaTeX sources, course PDF and updated one-page manuscript plan).

## Raw evidence
* raw/dataset/evidence/: final image/label hashes, source inventory, mapping audit, grouping and split plan, sample review and freeze evidence. Dataset manifest SHA-256: 5315b5fa2bccdbbbaf2f124c1b5b2d15bf9cb01cc2bf48e20616bf53c9fb24d8.
* raw/primary/archives/: original archive members for all six 25-epoch runs, including per-epoch results.csv, arguments, training audit, model source, protocols and checkpoint hashes.
* raw/primary/holdout/: six raw NPZ matching arrays, per-class CSVs, test results, protocols and original summary CSVs. The source archive member hashes were verified on extraction; image panels are not redistributed.
* raw/exploratory/: independent seed-0 50-epoch runs and the validation-only comparison.
* raw/phase09/continuation/: original continuation protocol, arguments, 50-epoch results.csv, audit and summary, checkpoint hashes and model source. The final 50+50 checkpoint is initialized from the prior best checkpoint with a new optimizer, not an uninterrupted 100-epoch schedule.
* raw/phase09/paired_validation/: exact aggregate JSON and data YAML from the verified paired-validation ZIP; the rounded per-class console excerpt is separately labeled as a transcription. Both checkpoints were evaluated on the same 1,200 validation images; neither was tested in Phase09.
* raw/preflight/ and model/: pinned runtime inventory, CPU smoke test and exact module/YAML/trainer excerpts; primary model module hash bffde35c91f2ef0ba9d1c896ed015be787fb30ab5d96536ef4a1a9b241caf0f2.
* raw/archive_inventory.json: exact hashes of the user-preserved original ZIPs. An archive member hash count of zero for the dataset ZIP means that there was no top-level member hash inventory used by this extraction step; its final manifest is independently hash-verified.
* raw/repo_payload_sha256.json: hashes of raw and model files in this package. Original archive manifests may list files intentionally omitted from the repository (images, weights and wheel).

## Reproduce training or inference (optional; do not do this for D3)
The user retained complete checkpoint/recovery ZIPs separately; these are intentionally not duplicated in this repository. Attach the original annotated Kaggle mirror ([aliabdelmenam/rdd-2022](https://www.kaggle.com/datasets/aliabdelmenam/rdd-2022)) and verified CS877_GPU_Recovery.zip as Kaggle inputs. The GPU recovery file includes the frozen 12K labels/evidence and pinned wheel; original images must be present and match their recorded hashes. Follow the numbered, commented cells in the notebooks. Kaggle may extract nested ZIPs. The recovery notebook addresses that case. If an input is mounted under a different path, change only the input path; preserve all hashes and split records. Do not use test scores to tune the models.

1. notebooks/CS877_Phase04_GPU_Setup_Extracted.ipynb: 04-01S and 04-02R after session restart or accelerator change.
2. notebooks/CS877_Phase05_Trainer_Preflight_AMP.ipynb: 05-01 and 05-02R; then Phase06 notebook 05-03 to archive preflight.
3. notebooks/CS877_Phase06_Matched_25Epochs.ipynb: 06-01 creates the fixed protocol. Run 06-02 once per variant/seed (baseline, custom; 0, 42, 123) by setting VARIANT and SEED. Always preserve downloaded complete-run backups. Use GPU0 only.
4. notebooks/CS877_Phase07_Recovery_and_Evaluation.ipynb: attach the original six completed run archives using the recovery input expected by the notebook (CS877_Six_Completed_Runs_Recovery.zip). Run the numbered recovery cells, 07-01 and 07-02. These use the same six frozen checkpoints, not new weights or tuned models.
5. notebooks/CS877_Phase08_Matched_50Epochs.ipynb: 08-01, independently train 08-02 / 08-03, then 08-04. Requires original seed-0 25-epoch reference archives; no test evaluation. This phase is exploratory.
6. Phase09: the continuation setup, training arguments, exact checkpoint hashes, per-epoch audit and paired-validation settings are available under raw/phase09/. A standalone Phase09 notebook was not supplied; these records support report regeneration, not a turnkey rerun of that training stage.
   
Kaggle training environment: Ultralytics 8.4.219, Torch 2.11.0+cu130, CUDA 13.0, Tesla T4, 640px, batch 32, SGD, lr0 0.01, AMP starting scale 128, identical protocol. Grid-sampling backward is not guaranteed deterministic even with warn-only deterministic mode. Notebook cells enforce archival integrity and refuse overwrites; re-running in an existing completed run directory is not required. All original archive names and hashes are in raw/archive_inventory.json. If recovering from only the completed run ZIPs, the combined recovery bundle can be reconstructed by attaching the user-preserved six ZIPs in the organized structure identified in Cell 07-00R/07-01; do not replace checkpoints with similarly named but different files.

## Data and rights
RDD2022 source: https://github.com/sekilab/RoadDamageDetector and https://doi.org/10.6084/m9.figshare.21431547.v1. Kaggle mirror is a third-party derivative. No original road images are included. The package is for course review; observe applicable dataset and software license terms before redistribution. Ultralytics upstream code and dependencies retain their original license (Ultralytics AGPL-3.0 or other applicable license). The included independent project source and notebooks are not claimed to supersede upstream terms. Use a private repo with instructor access unless release rights have been established.

## Submission status
Local Git tag `d3-final` is created in the accompanying Git bundle. It does not represent an uploaded GitHub release. To publish the course repository, create an empty GitHub repository you control, clone the accompanying bundle, add that repository's actual HTTPS URL as origin, push the main branch and tag, then create a GitHub Release named d3-final from that tag. Provide the instructor access and the repository/release URL. The genuine Turnitin report must be generated through the institution's authorized service. No similarity score or acceptance is claimed.
