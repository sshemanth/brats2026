# LAResSeg Experiment History

**Last updated:** 17 July 2026

## 1. Project Objective

LAResSeg is a lesion-aware brain metastasis segmentation framework built on nnU-Net v2. It predicts four clinically relevant regions from multimodal MRI:

| Region | Abbreviation |
|---|---:|
| Whole Tumor | WT |
| Tumor Core | TC |
| Enhancing Tumor | ET |
| Resection Cavity | RC |

The primary research objective is to improve segmentation robustness across all four regions, with particular emphasis on small-lesion detection and resection cavity segmentation. RC remains the most difficult target because it is rare, small, heterogeneous, and present primarily in post-treatment cases.

## 2. Evaluation Note

This document reports results from several evaluation settings:

- Training pseudo-Dice
- Full-volume internal validation Dice
- BraTS-MET Synapse hidden-test metrics
- Qualitative comparisons between submissions

These measurements are not directly interchangeable. Training pseudo-Dice is used only to monitor optimization and is not treated as evidence of generalization. Model-selection decisions are based primarily on full-volume validation and hidden-test performance.

## 3. Current Status

The current primary model is **ResEncL V3**, which combines:

- The Residual Encoder Large nnU-Net architecture
- Lesion-aware multi-region training
- Asymmetric Region Tversky and BCE loss
- Region-specific post-processing

ResEncL V3 Folds 0-3 have been completed and evaluated as a four-fold ensemble. The ensemble is the best overall configuration evaluated so far and was submitted to the hidden BraTS-MET Synapse test set as **submission 9771779**. It improved robustness, particularly for WT, while maintaining strong TC and ET performance.

Fold 4 was still training at the time of this evaluation. A five-fold ensemble remains a planned experiment and is therefore not ranked as an established result.

### Current Experiment Ranking

| Rank | Model | Status |
|---:|---|---|
| 1 | ResEncL V3 Four-Fold Ensemble (Folds 0-3) | Best overall performer |
| 2 | ResEncL V3 Single Fold 0 | Strong single-fold baseline |
| 3 | ResEncL V4 | Improved small-lesion recall, but produced lower overall hidden-test performance |

## 4. Experiment Summary

| ID | Experiment | Main Finding | Decision |
|---:|---|---|---|
| 1 | V1 Core-Cavity Weighted | Established an initial weighted multi-region baseline, but RC remained weak | Superseded |
| 2 | V2 Residual Attention | Improved the foreground mean over V1 | Used as the basis for V3 |
| 3 | V3 Asymmetric Tversky + BCE | Correct region reconstruction substantially improved TC performance | Retained |
| 4 | V3 RC Threshold Tuning | Improved RC Dice without retraining | Retained as post-processing baseline |
| 5 | V4 RCSafe | High training pseudo-Dice did not transfer to full-volume validation | Discontinued |
| 6 | Dataset102 RC-Only | Failed to learn RC under extreme class imbalance | Discontinued |
| 7 | Dataset103 RC-Positive | Learned RC but produced frequent false positives and zero-Dice cases | Discontinued |
| 8 | ResEncL V3 Fold 0 | Produced the most balanced internal validation result | Primary model |
| 9 | ResEncL V3 Fold 0 Synapse | Best evaluated single-fold hidden-test submission | Primary reference submission |
| 10 | ResEncL V3 Folds 0-1 Ensemble | Improved robustness and small-lesion detection, but reduced RC performance | Superseded by four-fold ensemble |
| 11 | ResEncL V4 | Improved small-lesion recall but underperformed ResEncL V3 overall on hidden data | Not selected |
| 12 | ResEncL V3 Folds 0-3 Ensemble | Best overall hidden-test result; strong WT, TC, and ET performance | Primary submission |

## 5. Detailed Experiment Log

### Experiment 1: V1 Core-Cavity Weighted Model

**Dataset:** `Dataset101_BraTSMET`

**Objective:**  
Improve TC and RC segmentation by assigning larger loss weights to these regions.

**Region weights:**

- WT: 1.0
- TC: 2.0
- ET: 1.0
- RC: 3.0

**Internal validation Dice:**

| Metric | Score |
|---|---:|
| Foreground mean | ~0.537 |
| WT | ~0.740 |
| TC | ~0.354 |
| ET | ~0.706 |
| RC | ~0.349 |

**Finding:**  
The weighted loss established a useful training direction, but TC and RC performance remained insufficient.

**Decision:**  
Superseded by V2.

---

### Experiment 2: V2 Residual Attention Model

**Dataset:** `Dataset101_BraTSMET`

**Objective:**  
Improve feature learning through residual blocks, attention-gated skip connections, and deep supervision.

**Internal validation Dice:**

| Metric | Score |
|---|---:|
| Foreground mean | ~0.553 |
| WT | ~0.756 |
| TC | ~0.364 |
| ET | ~0.721 |
| RC | ~0.370 |

**Finding:**  
V2 improved the overall foreground mean and produced modest gains across the target regions. RC segmentation nevertheless remained weak.

**Decision:**  
Used as the architectural foundation for V3.

---

### Experiment 3: V3 Residual Attention with Asymmetric Tversky and BCE

**Dataset:** `Dataset101_BraTSMET`

**Objective:**  
Improve learning under severe foreground imbalance using an Asymmetric Region Tversky and BCE loss.

**Critical configuration correction:**

```python
regions_class_order = [2, 1, 3, 4]
```

Earlier configurations reconstructed the region outputs in the wrong order. Correcting the mapping substantially improved TC performance. This improvement should therefore be interpreted partly as a configuration correction rather than solely as an architectural gain.

**Internal validation Dice:**

| Metric | Score |
|---|---:|
| Foreground mean | 0.658 |
| WT | 0.756 |
| TC | 0.766 |
| ET | 0.731 |
| RC | 0.380 |

**Finding:**  
V3 produced strong WT, TC, and ET segmentation and became the best four-region model at this stage. RC remained the principal limitation.

**Decision:**  
Retained as the main loss and training configuration.

---

### Experiment 4: V3 RC Threshold Tuning

**Objective:**  
Improve RC segmentation without retraining by tuning region-specific probability thresholds and removing small RC components.

**Selected validation parameters:**

| Parameter | Value |
|---|---:|
| WT threshold | 0.50 |
| TC threshold | 0.50 |
| ET threshold | 0.50 |
| RC threshold | 0.20 |
| Minimum RC size | 200 voxels |

**Internal validation Dice:**

| Metric | Score |
|---|---:|
| Foreground mean | 0.734 |
| WT | 0.750 |
| TC | 0.760 |
| ET | 0.725 |
| RC | **0.498** |

**Finding:**  
Region-specific post-processing substantially improved RC Dice while preserving WT, TC, and ET performance.

**Decision:**  
Retained as a strong validation baseline. Thresholds must still be checked on hidden data because aggressively tuned values may not generalize.

---

### Experiment 5: V4 RCSafe Four-Region Model

> This experiment is distinct from the later ResEncL V4 experiment.

**Objective:**  
Prioritize RC by increasing its loss weight to 5.0 while retaining a stable BCE component.

**Internal validation Dice:**

| Metric | Score |
|---|---:|
| Foreground mean | 0.606 |
| WT | 0.737 |
| TC | 0.737 |
| ET | 0.697 |
| RC | 0.254 |

**Finding:**  
The training pseudo-Dice reached approximately 0.684, but this did not translate to full-volume validation. The model performed worse than V3, particularly for RC.

**Decision:**  
Discontinued.

---

### Experiment 6: Dataset102 RC-Only Model

**Dataset:** `Dataset102_BraTSMET_RC`

**Data configuration:**  
All 1,296 training cases were converted to binary RC segmentation targets.

**Objective:**  
Determine whether a dedicated binary model could learn RC more effectively than the unified four-region model.

**Result:**  
Training pseudo-Dice remained at 0.0.

**Finding:**  
Only a small proportion of the training cases contained RC. The resulting class imbalance overwhelmed the binary training configuration despite foreground oversampling.

**Decision:**  
Discontinued.

---

### Experiment 7: Dataset103 RC-Positive-Only Model

**Dataset:** `Dataset103_BraTSMET_RCpos`

**Data configuration:**

- 168 RC-positive cases
- 36 RC-positive cases in Fold 0 validation
- Binary labels: background and RC

**Objective:**  
Remove RC-negative training cases and train a dedicated binary model exclusively on RC-positive examples.

**Result:**

- Tuned mean RC Dice: 0.398
- Zero Dice in 10 of 36 Fold 0 validation cases

**Finding:**  
The model learned RC appearance but lacked the anatomical and multi-region context provided by the unified model. It produced false-positive RC predictions and underperformed V3.

**Decision:**  
Discontinued. Training of Folds 1-4 was cancelled.

---

### Experiment 8: Residual Encoder Large V3

**Model:** `nnUNetTrainerCoreCavityV3ResEncL`

**Dataset:** `Dataset101_BraTSMET`

**Objective:**  
Replace the standard nnU-Net backbone with the Residual Encoder Large architecture while retaining the V3 lesion-aware loss.

**Fold 0 internal validation Dice:**

| Metric | Score |
|---|---:|
| Foreground mean | ~0.736 |
| WT | ~0.754 |
| TC | ~0.761 |
| ET | ~0.733 |
| RC | ~0.468 |

**Selected validation post-processing:**

| Parameter | Value |
|---|---:|
| WT threshold | 0.50 |
| TC threshold | 0.50 |
| ET threshold | 0.50 |
| RC threshold | 0.15 |
| Minimum RC size | 200 voxels |

**Finding:**  
ResEncL V3 produced the most balanced segmentation across all four regions. It improved RC while maintaining strong WT, TC, and ET performance.

**Decision:**  
Selected as the primary architecture. Continue training the remaining folds.

---

### Experiment 9: ResEncL V3 Fold 0 Synapse Submission

**Objective:**  
Evaluate ResEncL V3 Fold 0 on the hidden BraTS-MET Synapse dataset.

**Hidden-test results:**

| Metric | Score |
|---|---:|
| WT lesion-wise DSC | 0.6453 |
| TC lesion-wise DSC | 0.7154 |
| ET lesion-wise DSC | 0.6905 |
| RC lesion-wise DSC | 0.5674 |
| RC all-instance F1 | 0.6458 |

**Finding:**  
The model produced strong TC and ET results and achieved the best RC hidden-test performance obtained by the project to date. Remaining errors were concentrated in small-lesion detection and difficult post-treatment cases.

**Decision:**  
Retained as the reference single-fold submission.

---

### Experiment 10: ResEncL V3 Fold 0 and Fold 1 Ensemble

**Folds:** 0 and 1

**Objective:**  
Improve prediction stability and lesion detection by averaging outputs from independently trained folds.

**Hidden-test observation:**

- WT performance improved slightly.
- Small-lesion detection improved.
- TC and ET remained broadly similar.
- RC performance decreased slightly.

**Finding:**  
Ensembling improved robustness but did not produce uniform gains across all regions. RC appears particularly sensitive to probability averaging and post-processing thresholds.

**Decision:**  
Continue ensemble development after Fold 2 is completed. Retune RC post-processing specifically for ensemble probabilities rather than reusing single-fold thresholds.

---

### Experiment 11: ResEncL V4

**Model:** `nnUNetTrainerCoreCavityV4ResEncL`

**Objective:**  
Improve segmentation through balanced asymmetric loss, curriculum-based weighting, and an auxiliary recall loss.

**Observation:**  
V4 improved small-lesion recall, but its overall hidden-test performance was lower than that of ResEncL V3. The additional loss complexity did not translate into better overall generalization.

**Decision:**  
Not selected for the final ensemble. ResEncL V3 remains the primary architecture.

---

### Experiment 12: ResEncL V3 Four-Fold Ensemble

**Folds:** 0, 1, 2, and 3  
**Synapse submission ID:** `9771779`

**Objective:**  
Improve cross-fold robustness and hidden-test generalization by ensembling probability outputs from four independently trained ResEncL V3 folds.

**Overall instance metrics:**

| Region | Instance F1 |
|---|---:|
| WT | 0.7783 |
| TC | 0.8118 |
| ET | 0.8089 |
| RC | 0.5885 |

**Lesion-wise Dice:**

| Region | Dice |
|---|---:|
| WT | 0.6609 |
| TC | 0.7092 |
| ET | 0.6917 |
| RC | 0.5618 |

**Lesion-wise Normalized Surface Dice:**

| Region | NSD |
|---|---:|
| WT | 0.6798 |
| TC | 0.7614 |
| ET | 0.7596 |
| RC | 0.4457 |

**Lesion-wise HD95:**

| Region | HD95 |
|---|---:|
| WT | 75.02 |
| TC | 64.57 |
| ET | 64.99 |
| RC | 101.32 |

**Small-lesion instance F1:**

| Region | Small-lesion F1 |
|---|---:|
| WT | 0.3165 |
| TC | 0.4378 |
| ET | 0.4334 |
| RC | 0.0000 |

**Finding:**  
The four-fold ensemble produced the best overall hidden-test performance obtained by the project. It improved prediction robustness, particularly for WT, while maintaining strong TC and ET performance. RC remained the most difficult target, with a lesion-wise Dice of 0.5618, HD95 of 101.32, and no detected small RC instances under the small-lesion evaluation.

**Decision:**  
Selected as the current best submission and the reference configuration for the final five-fold ensemble.

## 6. Key Findings

### 6.1 Region reconstruction must be verified

The correct reconstruction order is:

```python
regions_class_order = [2, 1, 3, 4]
```

An incorrect order can produce misleading class-level results even when optimization appears normal.

### 6.2 Training pseudo-Dice is insufficient for model selection

Pseudo-Dice can substantially overestimate performance for rare and spatially sparse regions such as RC. Every candidate model must be evaluated using full-volume inference.

### 6.3 Unified multi-region training outperformed RC-only training

Both RC-only experiments underperformed the unified four-region model. Joint prediction of WT, TC, ET, and RC provides useful anatomical and contextual information.

### 6.4 Post-processing is model-specific

Thresholds tuned for one fold or architecture should not automatically be transferred to another model or ensemble. Ensemble averaging changes probability calibration and may require new threshold and component-size tuning.

### 6.5 Four-fold ensembling improved overall robustness

The ResEncL V3 four-fold ensemble produced the best overall hidden-test result, with particularly strong instance F1 for WT, TC, and ET. The gains were not uniform across every task: RC segmentation and small-lesion detection remain major limitations. Ensemble comparisons must therefore report region-level, lesion-level, and lesion-size-specific metrics rather than relying only on an overall mean.

### 6.6 Small-lesion detection remains the primary limitation

Small-lesion instance F1 remained low for WT, TC, and ET and was 0.0000 for RC. Improving the sensitivity to small lesions without substantially increasing false positives is the main remaining technical objective.

## 7. Next Steps

- [x] Prepare Datasets 101, 102, and 103.
- [x] Evaluate the V1-V3 architectures.
- [x] Evaluate RC-only and RC-positive-only training.
- [x] Complete ResEncL V3 Folds 0-3.
- [x] Evaluate the Fold 0 and Fold 0-1 Synapse submissions.
- [x] Evaluate ResEncL V4 on hidden data.
- [x] Build and evaluate the ResEncL V3 four-fold ensemble.
- [x] Submit the four-fold ensemble to Synapse (`9771779`).
- [ ] Complete ResEncL V3 Fold 4.
- [ ] Evaluate the final five-fold ensemble.
- [ ] Retune RC thresholds for the selected ensemble.
- [ ] Select the final BraTS 2026 submission configuration.
- [ ] Complete the LAResSeg thesis.
- [ ] Prepare the associated manuscript.
