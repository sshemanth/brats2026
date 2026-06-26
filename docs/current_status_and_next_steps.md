# Current Status and Next Steps

## Current Best Result

The current best validated model is:

    Dataset101_BraTSMET
    Trainer: nnUNetTrainerCoreCavityResidualAttentionV3
    Configuration: 3d_fullres
    Fold: 0
    Postprocessing: RC threshold tuning

## Current Best Metrics

| Region | Dice |
|---|---:|
| WT | 0.7507 |
| TC | 0.7604 |
| ET | 0.7254 |
| RC | 0.4988 |
| Foreground mean | 0.7349 |

## Current Best Postprocessing

| Region | Threshold |
|---|---:|
| WT | 0.50 |
| TC | 0.50 |
| ET | 0.50 |
| RC | 0.20 |

Additional filtering:

    Minimum RC component size = 200 voxels

## Experiments That Should Not Be Continued

| Experiment | Reason |
|---|---|
| V4 RCSafe | Real RC Dice dropped to about 0.2548 |
| Dataset102 RC-only | Pseudo Dice stayed zero |
| Dataset103 RC-positive-only | Tuned mean RC Dice only about 0.3985 |

## Immediate Next Step

Train V3 folds 1-4:

    nnUNetv2_train 101 3d_fullres 1 -tr nnUNetTrainerCoreCavityResidualAttentionV3 --npz
    nnUNetv2_train 101 3d_fullres 2 -tr nnUNetTrainerCoreCavityResidualAttentionV3 --npz
    nnUNetv2_train 101 3d_fullres 3 -tr nnUNetTrainerCoreCavityResidualAttentionV3 --npz
    nnUNetv2_train 101 3d_fullres 4 -tr nnUNetTrainerCoreCavityResidualAttentionV3 --npz

## After Folds 1-4

After all five folds are available:

1. Validate each fold.
2. Ensemble folds 0-4.
3. Retune RC threshold.
4. Compare ensemble RC Dice against fold0 V3 tuned RC Dice.
5. Prepare final prediction/export pipeline.

## Expected Goal

The ensemble should improve stability.

| Metric | Target |
|---|---:|
| RC Dice | >= 0.50 minimum |
| RC Dice | >= 0.60 desired |
| Foreground mean | >= 0.74 desired |
