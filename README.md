# LAResSeg: Lesion-Aware Segmentation of Brain Metastases

## Overview
**LAResSeg** is a custom, lesion-aware framework based on nnU-Net, designed for the accurate segmentation of brain metastases from multi-modal MRI scans. This project places a special emphasis on identifying and segmenting the **Resection Cavity (RC)**—a highly challenging, rare, and heterogeneous region primarily found in post-treatment cases. 

## Segmentation Targets
The framework predicts four distinct tumor sub-regions based on standard multi-modal MRI inputs (T1 pre-contrast, T1 post-contrast, T2, and FLAIR):

| Region | Abbreviation | Original Label |
| :--- | :--- | :--- |
| **Whole Tumor** | WT | 1, 2, 3, 4 |
| **Tumor Core** | TC | 1, 3, 4 |
| **Enhancing Tumor** | ET | 3 |
| **Resection Cavity** | RC | 4 |

> **Critical Configuration Note:** The correct reconstruction order for these regions in the `dataset.json` is `[2, 1, 3, 4]`. Earlier versions using standard sequential ordering reconstructed the Tumor Core (TC) incorrectly.

## Methodology & Model Evolution
This project evolved through multiple architectural and loss-function iterations to address the severe class imbalance and difficulty of the RC region. 

### Key Architectural Milestones
* **V1 & V2 (Baselines):** Started with standard 3D fullres nnU-Net using core-cavity weighted loss, progressing to a Residual Attention model. While WT, TC, and ET showed strong performance, RC segmentation remained weak.
* **V3 (Asymmetric Tversky BCE):** Implemented an asymmetric region Tversky + BCE loss tailored for imbalanced segmentation. Combined with probability threshold tuning (RC threshold = 0.20), this provided the first major breakthrough in RC Dice scores.
* **ResEncL V3 (Current SOTA):** Upgraded the backbone to **Residual Encoder Large (ResEncL)** while maintaining the V3 asymmetric loss. This architecture proved to be the most capable of handling the multi-region complexity and currently holds the best hidden test metrics.

### Experimental Dead Ends
To save compute and time for future contributors, the following approaches were tested and ultimately discarded:
* **RC-Only Binary Models:** Training binary models exclusively on RC (both on the full dataset and an RC-positive-only subset) failed to beat the multi-task V3 model. 
* **V4 RCSafe:** Attempted heavy curriculum weighting and high RC-focus. Training pseudo-Dice was artificially inflated and did not translate to real validation performance.

## Current State of the Art (SOTA)
The best performing single model on the hidden **BraTS-MET Synapse test set** is **ResEncL V3 (Fold 0)**.

**Optimal Post-Processing Parameters:**
* **WT, TC, ET Threshold:** 0.50
* **RC Threshold:** 0.15
* **Minimum RC Component Size:** 200 voxels

**Best Hidden Test Metrics:**
| Metric | Score |
| :--- | :--- |
| **ET Lesionwise DSC** | 0.6905 |
| **TC Lesionwise DSC** | 0.7154 |
| **WT Lesionwise DSC** | 0.6453 |
| **RC Lesionwise DSC** | 0.5674 |
| **RC All-Instance F1** | 0.6458 |

*Note: A 2-fold ensemble (Fold 0 + Fold 1) improved small-lesion detection and WT performance, but slightly decreased RC performance. Ensembling strategies are actively being refined.*

## Key Takeaways
1.  **Region Reconstruction is Fragile:** Always verify the `regions_class_order` in the dataset configuration.
2.  **Beware Pseudo Metrics:** Pseudo-Dice during training can be highly misleading, particularly for small/rare classes like RC. Always validate on full-volume real data.
3.  **Multi-task Beats Specialized Training:** A unified multi-region model (predicting WT, TC, ET, and RC together) outperformed isolated binary models aimed solely at RC.
4.  **Validation vs. Hidden Test Shifts:** Aggressive post-processing (like a 0.10 threshold for RC) may look good on validation sets but often fails to generalize to hidden test sets. Conservative thresholding is safer.

## Project Roadmap
- [x] Establish region-based nnU-Net baseline.
- [x] Optimize loss functions (Asymmetric Tversky + BCE).
- [x] Evaluate Residual Encoder Large (ResEncL) architecture.
- [x] Complete ResEncL V3 Folds 0 and 1.
- [ ] Complete training for ResEncL V3 Folds 2, 3, and 4.
- [ ] Evaluate 3-fold and 5-fold ensemble performance on the hidden test set.
- [ ] Finalize conservative RC post-processing parameters.
- [ ] Submit the final model to Synapse.
- [ ] Draft and finalize the LAResSeg manuscript.
