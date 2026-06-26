# Experiment History

This document records all major experiments performed for BraTS-MET brain metastasis segmentation, with special focus on resection cavity segmentation.

## Overall Goal

The main goal is to improve segmentation of:

- Whole tumor
- Tumor core
- Enhancing tumor
- Resection cavity

The hardest class is resection cavity because it is small, rare, and inconsistent across cases.

---

# Experiment 1: V1 Core-Cavity Weighted Model

## Name

    nnUNetTrainerCoreCavityWeighted

## Dataset

    Dataset101_BraTSMET

## Configuration

    3d_fullres

## Goal

Improve tumor core and resection cavity performance by applying higher region weights during training.

## Method

Used a custom weighted region Dice + BCE loss.

Region weights:

| Region | Weight |
|---|---:|
| WT | 1.0 |
| TC | 2.0 |
| ET | 1.0 |
| RC | 3.0 |

Oversampling:

    oversample_foreground_percent = 0.75

## Result

Old validation before final class-order correction:

| Metric | Dice |
|---|---:|
| Foreground mean | ~0.5375 |
| WT | ~0.7400 |
| TC | ~0.3542 |
| ET | ~0.7066 |
| RC | ~0.3492 |

## Conclusion

V1 improved the direction of training, but resection cavity Dice was still too low.

## Decision

Failed as final model. Continued to architecture improvement.

---

# Experiment 2: V2 Residual Attention Model

## Name

    nnUNetTrainerCoreCavityResidualAttention

## Dataset

    Dataset101_BraTSMET

## Configuration

    3d_fullres

## Goal

Improve segmentation using a stronger architecture with residual-style blocks and attention-gated skip connections.

## Method

Added:

- Residual encoder/decoder style blocks
- Attention gates on skip connections
- Custom forward pass for deep supervision compatibility

## Main Fixes During Development

Several technical issues were fixed:

1. Trainer constructor/signature mismatch
2. pydoc.locate(None) error
3. Dropout keyword argument error
4. Encoder forward pass issue
5. cuDNN / LD_LIBRARY_PATH issue
6. Inference returning deep-supervision list instead of a single tensor

## Result

Old validation before final class-order correction:

| Metric | Dice |
|---|---:|
| Foreground mean | ~0.5532 |
| WT | ~0.7561 |
| TC | ~0.3648 |
| ET | ~0.7213 |
| RC | ~0.3704 |

## Conclusion

V2 improved over V1, especially overall foreground quality, but RC was still weak.

## Decision

Partial success. Used V2 architecture as the base for V3.

---

# Experiment 3: V3 Residual Attention + Asymmetric Tversky BCE

## Name

    nnUNetTrainerCoreCavityResidualAttentionV3

## Dataset

    Dataset101_BraTSMET

## Configuration

    3d_fullres

## Goal

Keep the residual attention architecture but improve the loss function for imbalanced regions.

## Method

Used custom asymmetric region Tversky + BCE loss.

Region order:

    WT, TC, ET, RC

Loss settings:

    region_weights = [1.0, 2.5, 1.2, 3.0]
    alpha_fp       = [0.45, 0.90, 0.55, 0.55]
    beta_fn        = [0.55, 0.10, 0.45, 0.45]
    bce_pos_weight = [1.0, 0.75, 1.0, 3.0]
    bce_neg_weight = [1.0, 2.50, 1.25, 0.75]

Loss mixture:

    0.75 * Tversky loss + 0.25 * BCE loss

Oversampling:

    oversample_foreground_percent = 0.60

## Important Class-Order Fix

Originally, validation used an incorrect region class order.

Correct value:

    "regions_class_order": [2, 1, 3, 4]

This correction greatly improved TC Dice.

## Corrected Fold 0 Validation Result

| Metric | Dice |
|---|---:|
| Foreground mean | 0.6588 |
| WT | 0.7561 |
| TC | 0.7665 |
| ET | 0.7318 |
| RC | 0.3806 |

## Conclusion

V3 became the best full 4-region model after fixing regions_class_order.

However, RC was still not good enough.

## Decision

Keep V3 as the main model and improve RC with postprocessing.

---

# Experiment 4: V3 RC Threshold Tuning

## Dataset

    Dataset101_BraTSMET

## Base Model

    nnUNetTrainerCoreCavityResidualAttentionV3

## Goal

Improve RC Dice without retraining by tuning probability thresholds and connected-component filtering.

## Method

Used saved .npz probability maps from V3 validation.

Probability channel order:

| Channel | Region |
|---:|---|
| 0 | WT |
| 1 | TC |
| 2 | ET |
| 3 | RC |

Important orientation fix:

    gt_t = np.transpose(gt, (2, 1, 0))

Tested RC thresholds and minimum RC component sizes.

## Best Settings

| Region | Threshold |
|---|---:|
| WT | 0.50 |
| TC | 0.50 |
| ET | 0.50 |
| RC | 0.20 |

Additional postprocessing:

    Minimum RC component size = 200 voxels

## Best Result

| Metric | Dice |
|---|---:|
| WT | 0.7507 |
| TC | 0.7604 |
| ET | 0.7254 |
| RC | 0.4988 |
| Foreground mean | 0.7349 |

## Conclusion

This significantly improved RC from about 0.3806 to about 0.4988.

## Decision

This is the current best validated result.

---
# Experiment 5: V4 RCSafe Full 4-Region Model

## Name

    nnUNetTrainerCoreCavityResidualAttentionV4RCSafe

## Dataset

    Dataset101_BraTSMET

## Configuration

    3d_fullres

## Goal

Improve RC further by making a safer RC-focused full 4-region model.

## Method

Used V3-style residual attention but changed the loss weighting to focus more on RC.

Important settings:

    region_weights = [1.0, 1.3, 1.0, 5.0]
    RC beta_fn = 0.65
    RC bce_pos_weight = 4.0
    RC bce_neg_weight = 1.25
    oversample_foreground_percent = 0.75

Also used:

- Stable binary_cross_entropy_with_logits
- Empty-region masking for Tversky
- Safer weighting to avoid extreme oversegmentation

## Training Observation

Training pseudo Dice looked promising.

Around epochs 439-466:

| Region | Approximate pseudo Dice |
|---|---:|
| WT | 0.86-0.91 |
| TC | 0.80-0.89 |
| ET | 0.75-0.85 |
| RC | 0.55-0.68 |

Best observed RC pseudo Dice was around:

    0.6844

## Real Validation Result

| Metric | Dice |
|---|---:|
| Foreground mean | 0.6069 |
| WT | 0.7374 |
| TC | 0.7376 |
| ET | 0.6978 |
| RC | 0.2548 |

## Conclusion

Pseudo Dice was misleading. Real validation was much worse than V3 tuned.

## Decision

Failed. Do not use V4.

---

# Experiment 6: Dataset102 RC-Only Model

## Dataset

    Dataset102_BraTSMET_RC

## Goal

Train a binary RC-only model using all 1296 training cases.

## Input

Same four MRI channels as Dataset101.

## Labels

| Label | Meaning |
|---:|---|
| 0 | Background |
| 1 | Resection cavity |

## Dataset Creation

Converted Dataset101 labels:

    Original label 4 -> binary label 1
    Everything else -> 0

All 1296 cases were included.

## Trainer

    nnUNetTrainerRCOversample

Oversampling:

    oversample_foreground_percent = 0.85

## Result

Pseudo Dice stayed at:

    0.0

## Reason for Failure

Dataset102 included all 1296 cases, but only about 168 cases contained RC.

Most training cases were RC-negative. Foreground oversampling could not help when the selected case had no RC.

## Conclusion

The model did not learn RC.

## Decision

Failed. Stopped Dataset102 and moved to RC-positive-only Dataset103.

---

# Experiment 7: Dataset103 RC-Positive-Only Model

## Dataset

    Dataset103_BraTSMET_RCpos

## Goal

Train an RC-only binary model using only cases that actually contain RC.

## Input

Same four MRI channels as Dataset101.

## Labels

| Label | Meaning |
|---:|---|
| 0 | Background |
| 1 | Resection cavity |

## Dataset Creation

Only cases where original Dataset101 label 4 existed were included.

Total RC-positive cases:

    168

Fold0 RC-positive validation cases:

    36

The train/validation split was derived from Dataset101 fold0 to avoid validation leakage.

## Trainer

    nnUNetTrainerRCOversample

Oversampling:

    oversample_foreground_percent = 0.85

## Training Observation

Early training looked much better than Dataset102.

Examples:

| Epoch | RC pseudo Dice |
|---:|---:|
| 0 | 0.3822 |
| 1 | 0.5308 |
| 349 | 0.7399 |
| 369 | 0.7841 |
| 383 | 0.7534 |
| 410 | 0.7652 |
| 503 | 0.7498 |
| 598 | 0.7462 |
| 599 | 0.7399 |

## Checkpoint Behavior

checkpoint_best.pth stopped updating around epoch 350.

Training continued to about epoch 609, but the best checkpoint did not improve further.

## Validation Method

Because training was stopped early, nnUNetv2_train --val --val_best failed due to missing checkpoint_final.pth.

Workaround:

    Used nnUNetv2_predict with checkpoint_best.pth

Predicted the 36 RC-positive validation cases and saved probabilities.

## Hard Prediction Result

| Metric | Value |
|---|---:|
| n | 36 |
| Mean RC Dice | 0.3928 |
| Median RC Dice | 0.4501 |
| Min RC Dice | 0.0000 |
| Max RC Dice | 0.9308 |

## Threshold Tuning Result

Best tuning:

| Setting | Value |
|---|---:|
| RC threshold | 0.60 |
| Minimum component size | 200 |
| Mean RC Dice | 0.3985 |
| Median RC Dice | 0.4478 |
| Zero-Dice cases | 10 / 36 |

## Conclusion

Training pseudo Dice was misleading. Full-volume validation showed the model often predicted RC in the wrong location or completely missed RC.

Dataset103 did not beat V3 tuned RC.

Comparison:

| Model | RC Dice |
|---|---:|
| V3 tuned | ~0.4988 |
| Dataset103 tuned | ~0.3985 |

## Decision

Failed. Do not merge Dataset103 with V3. Do not train Dataset103 folds 1-4.

---

# Current Best Model

## Best Experiment

    Dataset101_BraTSMET
    nnUNetTrainerCoreCavityResidualAttentionV3
    3d_fullres
    Fold 0
    RC threshold tuning

## Best Known Metrics

| Metric | Dice |
|---|---:|
| WT | 0.7507 |
| TC | 0.7604 |
| ET | 0.7254 |
| RC | 0.4988 |
| Foreground mean | 0.7349 |

## Best Postprocessing

    WT threshold = 0.50
    TC threshold = 0.50
    ET threshold = 0.50
    RC threshold = 0.20
    Minimum RC component size = 200 voxels
    regions_class_order = [2, 1, 3, 4]

## Current Direction

Train V3 folds 1-4, then ensemble folds 0-4 and retune RC threshold on the ensemble.

---

# Final Experiment Ranking

| Rank | Experiment | Status | Reason |
|---:|---|---|---|
| 1 | V3 + RC threshold tuning | Best current | Best real validation result |
| 2 | V3 corrected raw | Good | Strong WT/TC/ET, weak RC |
| 3 | V2 residual attention | Partial success | Improved over V1 |
| 4 | V1 weighted loss | Weak | RC still low |
| 5 | Dataset103 RC-positive-only | Failed | Real validation mean only ~0.3985 |
| 6 | V4 RCSafe | Failed | RC dropped to ~0.2548 |
| 7 | Dataset102 RC-only | Failed | Pseudo Dice stayed zero |
