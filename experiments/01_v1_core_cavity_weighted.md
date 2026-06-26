# V1 - Core Cavity Weighted Trainer

## Trainer

nnUNetTrainerCoreCavityWeighted

## Goal

Improve tumor core and resection cavity segmentation using weighted region loss.

## Loss

WeightedRegionDiceBCELoss

## Region Weights

- WT: 1.0
- TC: 2.0
- ET: 1.0
- RC: 3.0

## Result

Old validation before final class-order correction:

- Foreground mean: about 0.5375
- WT: about 0.7400
- TC: about 0.3542
- ET: about 0.7066
- RC: about 0.3492

## Decision

Failed. RC remained too low.
