# V2 - Residual Attention Trainer

## Trainer

nnUNetTrainerCoreCavityResidualAttention

## Goal

Improve segmentation using residual blocks and attention-gated skip connections.

## Fixes Made

- Fixed trainer signature issues
- Fixed dropout kwargs issue
- Fixed encoder forward issue
- Fixed deep supervision inference output
- Fixed LD_LIBRARY_PATH / cuDNN execution issue

## Result

Old validation before final class-order correction:

- Foreground mean: about 0.5532
- WT: about 0.7561
- TC: about 0.3648
- ET: about 0.7213
- RC: about 0.3704

## Decision

Partial improvement. Used as base architecture for V3.
