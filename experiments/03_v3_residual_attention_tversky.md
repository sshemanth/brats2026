# V3 - Residual Attention with Asymmetric Tversky BCE

## Trainer

nnUNetTrainerCoreCavityResidualAttentionV3

## Goal

Use the residual-attention architecture with a better asymmetric region loss.

## Loss

AsymmetricRegionTverskyBCELoss

## Loss Settings

Region order: WT, TC, ET, RC

- region_weights = [1.0, 2.5, 1.2, 3.0]
- alpha_fp = [0.45, 0.90, 0.55, 0.55]
- beta_fn = [0.55, 0.10, 0.45, 0.45]
- bce_pos_weight = [1.0, 0.75, 1.0, 3.0]
- bce_neg_weight = [1.0, 2.50, 1.25, 0.75]

Loss mixture:

- 0.75 * Tversky loss
- 0.25 * BCE per region

## Corrected Validation

After fixing regions_class_order to [2, 1, 3, 4]:

- Foreground mean: 0.6588
- WT: 0.7561
- TC: 0.7665
- ET: 0.7318
- RC: 0.3806

## Decision

Best full 4-region model before postprocessing.
