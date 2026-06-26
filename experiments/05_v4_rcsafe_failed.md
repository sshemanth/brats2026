# V4 RCSafe Failed Experiment

## Trainer

nnUNetTrainerCoreCavityResidualAttentionV4RCSafe

## Goal

Improve RC Dice by using safer RC-focused weighting.

## Training Observation

Training pseudo Dice looked promising, with RC sometimes around 0.55 to 0.68.

## Real Validation

- Foreground mean: 0.6069
- WT: 0.7374
- TC: 0.7376
- ET: 0.6978
- RC: 0.2548

## Decision

Failed. Real RC Dice was much worse than V3 tuned RC Dice.
