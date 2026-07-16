# LAResSeg: Lesion-Aware Segmentation of Brain Metastases

## Overview

**LAResSeg** is a lesion-aware 3D medical image segmentation framework based on nnU-Net v2. It is designed to segment brain metastases and post-surgical resection cavities from multimodal MRI, with particular emphasis on small-lesion detection and the rare, heterogeneous resection cavity region.

The current best configuration is a four-fold ensemble of **Residual Encoder Large V3 (ResEncL V3)** models trained on Folds 0-3. This ensemble produced the strongest overall hidden-test performance obtained by the project and was evaluated as **Synapse submission 9771779**.

## MRI Inputs

LAResSeg uses four MRI sequences:

- Pre-contrast T1-weighted MRI
- Post-contrast T1-weighted MRI
- T2-weighted MRI
- T2-FLAIR MRI

## Segmentation Targets

| Region | Abbreviation | Original labels |
|---|---:|---:|
| Whole Tumor | WT | 1, 2, 3, 4 |
| Tumor Core | TC | 1, 3, 4 |
| Enhancing Tumor | ET | 3 |
| Resection Cavity | RC | 4 |

> **Critical configuration:** The correct nnU-Net region reconstruction order is `regions_class_order = [2, 1, 3, 4]`. Earlier sequential ordering reconstructed the Tumor Core incorrectly.

## Method Development

The framework evolved through a sequence of architectural, loss-function, and post-processing experiments:

1. **V1 Core-Cavity Weighted:** Established the initial weighted multi-region baseline, but TC and RC performance remained limited.
2. **V2 Residual Attention:** Added residual blocks, attention-gated skip connections, and deep supervision, improving the overall foreground mean.
3. **V3 Asymmetric Tversky and BCE:** Improved learning under severe class imbalance. Correcting `regions_class_order` also substantially improved TC reconstruction.
4. **ResEncL V3:** Replaced the standard backbone with the Residual Encoder Large architecture while retaining the V3 lesion-aware loss. This became the strongest and most balanced model.
5. **ResEncL V3 Four-Fold Ensemble:** Combined Folds 0-3 to improve cross-fold robustness and hidden-test generalization.

### Approaches Not Selected

- **RC-only binary training:** Training on all cases failed under extreme foreground imbalance.
- **RC-positive-only training:** Learned RC appearance but produced false positives and underperformed the unified four-region model.
- **V4 RCSafe:** Higher RC weighting did not transfer reliably from training pseudo-Dice to full-volume validation.
- **ResEncL V4:** Improved small-lesion recall but produced lower overall hidden-test performance than ResEncL V3.

See [the complete experiment history](docs/experiment_history.md) for detailed configurations, validation results, and experiment-level decisions.

## Current Best Configuration

| Item | Value |
|---|---|
| Architecture | ResEncL V3 |
| Ensemble | Folds 0-3 |
| Synapse submission | `9771779` |
| Status | Best overall evaluated configuration |

### Hidden-Test Results

| Region | Instance F1 | Lesion-wise Dice | Lesion-wise NSD | Lesion-wise HD95 | Small-lesion F1 |
|---|---:|---:|---:|---:|---:|
| WT | 0.7783 | 0.6609 | 0.6798 | 75.02 | 0.3165 |
| TC | 0.8118 | 0.7092 | 0.7614 | 64.57 | 0.4378 |
| ET | 0.8089 | 0.6917 | 0.7596 | 64.99 | 0.4334 |
| RC | 0.5885 | 0.5618 | 0.4457 | 101.32 | 0.0000 |

The four-fold ensemble improved robustness, particularly for WT, while maintaining strong TC and ET performance. RC remained the most difficult region, and small-lesion detection—especially small RC detection—remains the main technical limitation.

## Experiment Status

| Fold | Status |
|---|---|
| Fold 0 | Completed |
| Fold 1 | Completed |
| Fold 2 | Completed |
| Fold 3 | Completed |
| Fold 4 | Training at the time of the four-fold evaluation |

- Four-fold ensemble completed
- Hidden-test submission completed
- Best submission ID: `9771779`

## Key Findings

1. **Region reconstruction is configuration-sensitive.** An incorrect `regions_class_order` can produce misleading class-level performance even when training appears normal.
2. **Training pseudo-Dice is not sufficient for model selection.** Rare and spatially sparse regions such as RC require full-volume validation.
3. **Unified multi-region training outperformed RC-only training.** Joint prediction provides anatomical context that isolated binary models lack.
4. **Post-processing is model-specific.** Thresholds selected for a single fold should not automatically be applied to an ensemble because probability calibration changes after averaging.
5. **Ensembling improved overall robustness but did not solve small-lesion detection.** Lesion-size-specific metrics remain necessary alongside aggregate Dice and F1.

## Roadmap

- [x] Establish the region-based nnU-Net baseline.
- [x] Evaluate weighted, residual-attention, and asymmetric-loss variants.
- [x] Evaluate RC-only and RC-positive-only training.
- [x] Select ResEncL V3 as the primary architecture.
- [x] Complete ResEncL V3 Folds 0-3.
- [x] Build and evaluate the four-fold ensemble.
- [x] Submit the four-fold ensemble to Synapse (`9771779`).
- [ ] Complete ResEncL V3 Fold 4.
- [ ] Build and evaluate the five-fold ensemble.
- [ ] Retune RC post-processing for the selected ensemble.
- [ ] Select the final BraTS 2026 challenge configuration.
