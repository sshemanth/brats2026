# Brain Tumor Segmentation

![Python](https://img.shields.io/badge/Python-3.12-blue)
![nnU-Net](https://img.shields.io/badge/Framework-nnU--Net%20v2-green)
![Task](https://img.shields.io/badge/Task-BraTS--MET%20Segmentation-purple)
![Data](https://img.shields.io/badge/Data-Not%20Included-red)
![Status](https://img.shields.io/badge/Best%20Model-V3%20RC%20Tuned-success)

Custom nnU-Net v2 experimentation for **BraTS-MET brain metastasis segmentation**, with a focused objective of improving **resection cavity segmentation** while preserving strong whole tumor, tumor core, and enhancing tumor performance.

This repository contains only code, configuration files, experiment documentation, and small result summaries.
Large medical images, labels, checkpoints, predictions, and nnU-Net working folders are intentionally excluded.

---

## Project Summary

Brain metastasis segmentation is challenging because the target regions can be small, heterogeneous, and clinically important. This project explores multiple nnU-Net v2 modifications to improve segmentation of:

| Region | Meaning          |
| ------ | ---------------- |
| WT     | Whole Tumor      |
| TC     | Tumor Core       |
| ET     | Enhancing Tumor  |
| RC     | Resection Cavity |

The best current approach is a **residual attention nnU-Net trainer with asymmetric region Tversky/BCE loss and calibrated RC postprocessing**.

---

## Current Best Model

| Item                | Value                                                                |
| ------------------- | -------------------------------------------------------------------- |
| Dataset             | `Dataset101_BraTSMET`                                                |
| Configuration       | `3d_fullres`                                                         |
| Trainer             | `nnUNetTrainerCoreCavityResidualAttentionV3`                         |
| Fold                | `0`                                                                  |
| Best postprocessing | RC-calibrated thresholding                                           |
| Current direction   | Train V3 folds `1-4`, ensemble folds `0-4`, then retune RC threshold |

### Best Fold 0 Metrics

| Region          |   Dice |
| --------------- | -----: |
| WT              | 0.7507 |
| TC              | 0.7604 |
| ET              | 0.7254 |
| RC              | 0.4988 |
| Foreground Mean | 0.7349 |

### Best Postprocessing Settings

| Output Region | Threshold |
| ------------- | --------: |
| WT            |      0.50 |
| TC            |      0.50 |
| ET            |      0.50 |
| RC            |      0.20 |

Additional RC postprocessing:

| Setting                   |          Value |
| ------------------------- | -------------: |
| Minimum RC component size |     200 voxels |
| `regions_class_order`     | `[2, 1, 3, 4]` |

---

## Dataset Label Mapping

Original BraTS-MET labels:

| Label | Name       | Meaning                                       |
| ----: | ---------- | --------------------------------------------- |
|     0 | Background | Non-tumor tissue                              |
|     1 | NETC       | Nonenhancing Tumor Core                       |
|     2 | SNFH       | Surrounding Nonenhancing FLAIR Hyperintensity |
|     3 | ET         | Enhancing Tumor                               |
|     4 | RC         | Resection Cavity                              |

Region-based training labels:

| Region | Original Labels |
| ------ | --------------- |
| WT     | `(1, 2, 3, 4)`  |
| TC     | `(1, 3, 4)`     |
| ET     | `(3,)`          |
| RC     | `(4,)`          |

Correct region reconstruction order:

```python
pred[wt] = 2
pred[tc] = 1
pred[et] = 3
pred[rc] = 4
```

The correct `regions_class_order` is:

```json
[2, 1, 3, 4]
```

This was a critical correction. The earlier `[1, 2, 3, 4]` order produced incorrect class reconstruction.

---

## Repository Structure

```text
Brain-Tumor-Segmentation/
├── README.md
├── .gitignore
├── requirements.txt
├── environment.yml
├── configs/
│   ├── dataset101_BraTSMET.json
│   ├── v3_rc_postprocessing.json
│   └── paths.example.env
├── nnunet_trainers/
│   ├── nnUNetTrainerCoreCavityWeighted.py
│   ├── nnUNetTrainerCoreCavityResidualAttention.py
│   ├── nnUNetTrainerCoreCavityResidualAttentionV3.py
│   ├── nnUNetTrainerCoreCavityResidualAttentionV4RCSafe.py
│   └── nnUNetTrainerRCOversample.py
├── scripts/
│   ├── audit_labels.py
│   ├── setup_brats_met_dataset.py
│   ├── create_dataset102_rc_only.py
│   ├── create_dataset103_rc_positive_only.py
│   └── train_v3_folds_1_4.sh
├── postprocessing/
│   ├── tune_v3_rc_thresholds.py
│   ├── apply_v3_rc_postprocessing.py
│   └── convert_regions_to_labels.py
├── evaluation/
│   ├── evaluate_regions.py
│   └── evaluate_rc_only.py
├── experiments/
│   ├── 00_experiment_summary.md
│   ├── 01_v1_core_cavity_weighted.md
│   ├── 02_v2_residual_attention.md
│   ├── 03_v3_residual_attention_tversky.md
│   ├── 04_v3_rc_threshold_tuning.md
│   ├── 05_v4_rcsafe_failed.md
│   ├── 06_dataset102_rc_only_failed.md
│   └── 07_dataset103_rcpos_failed.md
├── results/
│   ├── v3_rc_threshold_tuning_results.csv
│   ├── v3_rc_threshold_tuning_results.json
│   └── bucket_paths.md
└── docs/
    ├── labels_and_regions.md
    ├── experiment_history.md
    ├── current_status_and_next_steps.md
    ├── storage_policy.md
    └── troubleshooting.md
```

---

## Environment Setup

Clone the repository:

```bash
git clone https://github.com/sshemanth/Brain-Tumor-Segmentation.git
cd Brain-Tumor-Segmentation
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Set nnU-Net paths:

```bash
export nnUNet_raw=/mnt/data_storage/nnUNet_raw
export nnUNet_preprocessed=/data/nnUNet_preprocessed
export nnUNet_results=/data/nnUNet_results
```

Optional: create a local environment file from the example config:

```bash
cp configs/paths.example.env .env
```

---

## Dataset101 Configuration

Main dataset:

```text
Dataset101_BraTSMET
```

Expected nnU-Net raw folder:

```text
/mnt/data_storage/nnUNet_raw/Dataset101_BraTSMET
```

Expected structure:

```text
Dataset101_BraTSMET/
├── dataset.json
├── imagesTr/
├── imagesTs/
└── labelsTr/
```

Channel mapping:

| Channel | Modality         |
| ------: | ---------------- |
|  `0000` | T1 pre-contrast  |
|  `0001` | T1 post-contrast |
|  `0002` | T2               |
|  `0003` | FLAIR            |

---

## Training

Train V3 folds `1-4`:

```bash
cd /data

export nnUNet_raw=/mnt/data_storage/nnUNet_raw
export nnUNet_preprocessed=/data/nnUNet_preprocessed
export nnUNet_results=/data/nnUNet_results

for FOLD in 1 2 3 4
do
  env -u LD_LIBRARY_PATH \
    nnUNetv2_train 101 3d_fullres ${FOLD} \
    -tr nnUNetTrainerCoreCavityResidualAttentionV3 \
    --npz
done
```

Or run the launcher script:

```bash
bash scripts/train_v3_folds_1_4.sh
```

---

## Postprocessing

Best known V3 fold0 RC tuning:

```text
WT threshold = 0.50
TC threshold = 0.50
ET threshold = 0.50
RC threshold = 0.20
Minimum RC component size = 200 voxels
```

Tune RC thresholds:

```bash
python postprocessing/tune_v3_rc_thresholds.py
```

Important orientation note:

```python
gt_t = np.transpose(gt, (2, 1, 0))
```

Ground-truth NIfTI arrays are stored as `(X, Y, Z)`, while probability maps are evaluated as `(Z, Y, X)`.

---

## Experiment Summary

| Rank | Experiment                  | Status          | Key Result                         |
| ---: | --------------------------- | --------------- | ---------------------------------- |
|    1 | V3 + RC threshold tuning    | Best current    | RC Dice ≈ 0.4988, FG mean ≈ 0.7349 |
|    2 | V3 corrected raw            | Strong          | WT/TC/ET strong, RC still weak     |
|    3 | V2 residual attention       | Partial success | Improved over V1                   |
|    4 | V1 weighted loss            | Weak            | RC remained low                    |
|    5 | Dataset103 RC-positive-only | Failed          | Tuned RC Dice ≈ 0.3985             |
|    6 | V4 RCSafe                   | Failed          | RC dropped to ≈ 0.2548             |
|    7 | Dataset102 RC-only          | Failed          | Pseudo Dice stayed 0.0             |

Detailed experiment notes are available in:

```text
docs/experiment_history.md
experiments/
```

---

## Key Lessons

1. Region reconstruction order matters.

   * Correct: `[2, 1, 3, 4]`
   * Incorrect: `[1, 2, 3, 4]`

2. Pseudo Dice can be misleading.

   * V4 and Dataset103 showed promising pseudo Dice but failed on real validation.

3. RC-only training did not outperform the full multitask model.

   * Dataset102 failed because most cases were RC-negative.
   * Dataset103 improved training behavior but failed full-volume validation.

4. Best current approach is full-region V3 with calibrated RC postprocessing.

---

## Storage Policy

This repository does **not** include:

* Raw BraTS-MET data
* Medical image files
* Ground-truth label volumes
* nnU-Net preprocessed folders
* Model checkpoints
* Prediction outputs
* `.npz` probability maps
* Large logs or archives

Excluded file types include:

```text
*.nii
*.nii.gz
*.pth
*.pt
*.ckpt
*.npz
*.pkl
*.npy
```

Large artifacts should be stored in cloud storage, not GitHub.

Recommended bucket organization:

```text
final_results/
├── v3_corrected_fold0/
└── v3_corrected_rc_tuned_fold0/

failed_experiments/
├── v4_rcsafe_fold0/
├── dataset102_rc_only_zero_dice_fold0/
└── dataset103_rcpos_failed_fold0/
```

---

## Current Next Steps

* Train V3 folds `1-4`
* Validate all folds
* Ensemble folds `0-4`
* Retune RC threshold on ensemble predictions
* Target RC Dice:

  * Minimum: `>= 0.50`
  * Desired: `>= 0.60`
* Target foreground mean:

  * Desired: `>= 0.74`

---

## Project Status

| Component                   | Status   |
| --------------------------- | -------- |
| Dataset101 setup            | Complete |
| V1 experiment               | Complete |
| V2 experiment               | Complete |
| V3 fold0                    | Complete |
| V3 RC tuning                | Complete |
| V4 RCSafe                   | Failed   |
| Dataset102 RC-only          | Failed   |
| Dataset103 RC-positive-only | Failed   |
| V3 folds 1-4                | Next     |
| Five-fold ensemble          | Planned  |

---

## Important Disclaimer

This repository is for research and experimentation only.

It is not intended for clinical diagnosis, treatment planning, or medical decision-making. All medical data and trained model artifacts must be handled according to the relevant data-use agreements, privacy requirements, and institutional policies.

---

## Author

**Sri Sai Hemanth Bollepalli**

Project: Brain Tumor Segmentation using custom nnU-Net v2 trainers for BraTS-MET metastasis segmentation.

