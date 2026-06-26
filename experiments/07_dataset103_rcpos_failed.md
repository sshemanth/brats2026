# Dataset103 RC-positive-only Failed Experiment

## Dataset

Dataset103_BraTSMET_RCpos

## Goal

Train RC-only model using only RC-positive cases.

## Cases

- Total RC-positive cases: 168
- Fold0 RC-positive validation cases: 36

## Training Observation

Pseudo Dice looked strong:

- Often reached 0.70 to 0.78
- Best-looking epochs were around 350 to 600

## Real Validation

Hard prediction on 36 RC-positive validation cases:

- Mean RC Dice: 0.3928
- Median RC Dice: 0.4501
- Min RC Dice: 0.0
- Max RC Dice: 0.9308

Best threshold-tuned result:

- Threshold: 0.60
- Minimum component size: 200
- Mean RC Dice: 0.3985
- Zero-Dice cases: 10 / 36

## Decision

Failed. Dataset103 did not beat V3 tuned RC Dice of about 0.4988.
