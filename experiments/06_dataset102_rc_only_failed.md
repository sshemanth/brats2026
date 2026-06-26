# Dataset102 RC-only Failed Experiment

## Dataset

Dataset102_BraTSMET_RC

## Goal

Train a binary RC-only model using all 1296 cases.

## Labels

- 0: background
- 1: resection cavity

## Result

Pseudo Dice stayed at 0.0.

## Reason

Only about 168 of 1296 cases contain RC. Most cases are RC-negative, so the model did not learn useful RC segmentation.

## Decision

Failed. Do not use.
