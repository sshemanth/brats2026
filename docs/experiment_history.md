# 🧠 BraTS-MET Segmentation (LAResSeg)
**Full Project Status & Experiment Documentation**

---

## 📑 Part I: Executive Summary & Current Status

The primary objective of the LAResSeg project is to improve brain metastasis segmentation across four regions: Whole Tumor (WT), Tumor Core (TC), Enhancing Tumor (ET), and the Resection Cavity (RC). 

The project has successfully established the **ResEncL V3** architecture as the optimal backbone, producing a more balanced segmentation than previous models. While current results show robust segmentation for WT, TC, and ET, the **Residual Cavity (RC)** remains a persistent bottleneck due to its small size, rarity, and anatomical inconsistency. The project is currently focused on multi-fold ensembling and dynamic post-processing to finalize the best possible submission.

### 🏆 Updated Experiment Ranking

| Rank | Experiment | Status | Result / Reason |
| :--- | :--- | :--- | :--- |
| **1** | **ResEncL V3 (5-fold Ensemble)** | **In Progress** | Expected strongest final model |
| **2** | ResEncL V3 Fold 0 | Best Current Model | Best single-fold performance |
| **3** | ResEncL V3 Fold 0 + Fold 1 Ensemble | Moderate Improvement | Improved robustness & small-lesion detection |
| **4** | V3 + RC Threshold Tuning | Strong Baseline | Best standard validation performance |
| **5** | V3 Corrected Raw | Good | Strong WT, TC, ET performance |
| **6** | V2 Residual Attention | Partial Success | Improved over V1 |
| **7** | V1 Core-Cavity Weighted | Initial Improvement | RC remained weak |
| **8** | Dataset103 (RC-Positive) | Failed | Did not outperform V3 |
| **9** | ResEncL V4 | Discontinued | Plateaued during training |
| **10** | Dataset102 (RC-Only) | Failed | Did not learn RC effectively |

---

## 🎯 Part II: Strategic Roadmap & Action Items

### Current Phase: Experiment 12 (Project Status)

**Completed Milestones:**
- [x] Dataset preparation (101, 102, 103)
- [x] Baseline & V1–V3 architectural proofs
- [x] RC threshold tuning & binary experiments
- [x] ResEncL V3 Fold 0 & Fold 1 evaluations
- [x] ResEncL Fold 0 + Fold 1 ensemble Synapse submission
- [x] ResEncL V4 experiment (Discontinued)

**Ongoing Action Items:**
- [ ] **In Progress:** ResEncL V3 Fold 2 training.

**Planned Action Items:**
- [ ] Complete training for folds 2–4.
- [ ] Build a three-fold ensemble.
- [ ] Build the final five-fold ensemble.
- [ ] Perform RC threshold tuning on the ensemble output.
- [ ] Submit the final BraTS 2026 model.
- [ ] Complete the LAResSeg thesis.
- [ ] Prepare the journal manuscript.

---

## 🔬 Part III: Detailed Experiment Log

### Experiment 1: V1 Core-Cavity Weighted Model
* **Dataset:** `Dataset101_BraTSMET`
* **Goal:** Improve TC and RC by applying higher region weights (WT: 1.0, TC: 2.0, ET: 1.0, RC: 3.0).
* **Result (Dice):** Foreground Mean: ~0.537 | WT: ~0.740 | TC: ~0.354 | ET: ~0.706 | RC: ~0.349
* **Decision:** Failed as final model. Improved training direction, but RC Dice remained too low. 

### Experiment 2: V2 Residual Attention Model
* **Dataset:** `Dataset101_BraTSMET`
* **Goal:** Improve architecture with residual blocks, attention-gated skip connections, and deep supervision.
* **Result (Dice):** Foreground Mean: ~0.553 | WT: ~0.756 | TC: ~0.364 | ET: ~0.721 | RC: ~0.370
* **Decision:** Partial success. Overall foreground improved. Adopted as the architectural baseline for V3.

### Experiment 3: V3 Residual Attention + Asymmetric Tversky BCE
* **Dataset:** `Dataset101_BraTSMET`
* **Goal:** Improve the loss function using an Asymmetric Region Tversky + BCE loss. 
* **Key Fix:** Corrected `regions_class_order` to `[2, 1, 3, 4]`, massively improving TC scores.
* **Result (Dice):** Foreground Mean: 0.658 | WT: 0.756 | TC: 0.766 | ET: 0.731 | RC: 0.380
* **Decision:** Best full 4-region model at the time. Retained as main model.

### Experiment 4: V3 RC Threshold Tuning
* **Goal:** Improve RC Dice without retraining by tuning probability thresholds.
* **Best Settings:** WT, TC, ET thresholds = 0.50 | RC threshold = 0.20 | Min RC size = 200 voxels.
* **Result (Dice):** Foreground Mean: 0.734 | WT: 0.750 | TC: 0.760 | ET: 0.725 | **RC: 0.498**
* **Decision:** Significant RC improvement. Established as a strong baseline.

### Experiment 5: V4 RCSafe Full 4-Region Model
* **Goal:** Shift loss weighting heavily toward RC (Weight = 5.0) with stable BCE.
* **Result (Dice):** Foreground Mean: 0.606 | WT: 0.737 | TC: 0.737 | ET: 0.697 | RC: 0.254
* **Conclusion:** Pseudo-Dice during training (0.684) was misleading. Real validation underperformed.
* **Decision:** Failed. Discontinued.

### Experiment 6: Dataset102 RC-Only Model
* **Dataset:** `Dataset102_BraTSMET_RC` (All 1,296 cases, converted to binary RC labels).
* **Result:** Training pseudo-Dice remained at 0.0. 
* **Conclusion:** Extreme class imbalance overwhelmed foreground oversampling.
* **Decision:** Failed. Discontinued.

### Experiment 7: Dataset103 RC-Positive-Only Model
* **Dataset:** `Dataset103_BraTSMET_RCpos` (Only the 168 cases containing RC labels).
* **Result:** Tuned Mean RC Dice: 0.398 (10/36 cases had zero Dice).
* **Conclusion:** The binary isolated model hallucinated RC locations and underperformed compared to the V3 4-region model. 
* **Decision:** Failed. Cancelled folds 1-4.

### Experiment 8: Residual Encoder Large (ResEncL) V3
* **Model:** `nnUNetTrainerCoreCavityV3ResEncL`
* **Goal:** Replace standard nnU-Net backbone with the Residual Encoder Large architecture while retaining lesion-aware multi-region loss.
* **Fold 0 Validation (Dice):** Foreground Mean: ~0.736 | WT: ~0.754 | TC: ~0.761 | ET: ~0.733 | RC: ~0.468
* **Best Post-processing:** WT/TC/ET thresh = 0.50 | RC thresh = 0.15 | Min RC size = 200 voxels.
* **Decision:** Produced more balanced segmentation. Became the primary model for subsequent experiments; continue training folds 1–4.

### Experiment 9: ResEncL V3 Fold 0 Synapse Submission
* **Goal:** Evaluate the trained Fold 0 model on the hidden BraTS-MET test dataset.
* **Observation:** Good WT, TC, and ET segmentation. RC remained the most challenging region, and small lesion detection was limited.
* **Decision:** Continue with fold ensembling to improve robustness.

### Experiment 10: ResEncL V3 Fold 0 + Fold 1 Ensemble
* **Folds:** Fold 0 + Fold 1
* **Goal:** Improve robustness and lesion detection through multi-fold ensemble inference.
* **Observation:** Slight improvement in WT and better small-lesion F1 compared to Fold 0. ET and TC remained similar. RC performance decreased slightly.
* **Decision:** Two-fold ensemble improved robustness but didn't clearly outperform the best single-fold. Proceed with Fold 2 training for a three-fold ensemble.

### Experiment 11: ResEncL V4
* **Model:** `nnUNetTrainerCoreCavityV4ResEncL`
* **Goal:** Improve segmentation via balanced asymmetric loss, curriculum weighting, and auxiliary recall loss.
* **Observation:** Training plateaued after approximately Epoch 745–845. No meaningful validation improvement was observed, and training was stopped manually.
* **Decision:** V4 did not demonstrate clear improvement. Discontinued; continuing development using V3.
