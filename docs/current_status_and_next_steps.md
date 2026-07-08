# Current Project Status

## Completed

- Dataset101_BraTSMET preparation
- Region-based nnU-Net baseline
- V1 Core-Cavity Weighted model
- V2 Residual Attention model
- V3 Residual Attention model
- RC threshold tuning
- Dataset102 RC-only experiment
- Dataset103 RC-positive experiment
- ResEncL V3 Fold 0
- ResEncL V3 Fold 1
- ResEncL Fold 0 + Fold 1 ensemble submission
- ResEncL V4 experiment

## Ongoing

```text
ResEncL V3 Fold 2 training
```

## Planned

- Complete folds 2–4.
- Build a three-fold ensemble.
- Build the final five-fold ensemble.
- Perform RC threshold tuning on the ensemble.
- Submit the final BraTS 2026 model.
- Complete the LAResSeg thesis.
- Prepare the journal manuscript.

---

# Updated Experiment Ranking

| Rank | Experiment | Status | Reason |
|------|------------|--------|--------|
| 1 | ResEncL V3 (5-fold Ensemble) | In Progress | Expected strongest final model |
| 2 | ResEncL V3 Fold 0 | Best Current Model | Best single-fold performance |
| 3 | ResEncL V3 Fold 0 + Fold 1 Ensemble | Moderate Improvement | Improved robustness and small-lesion detection |
| 4 | V3 + RC Threshold Tuning | Strong Baseline | Best standard validation performance |
| 5 | V3 Corrected Raw | Good | Strong WT, TC, ET performance |
| 6 | V2 Residual Attention | Partial Success | Improved over V1 |
| 7 | V1 Core-Cavity Weighted | Initial Improvement | RC remained weak |
| 8 | Dataset103 RC-Positive | Failed | Did not outperform V3 |
| 9 | ResEncL V4 | Discontinued | Plateaued during training |
| 10 | Dataset102 RC-Only | Failed | Did not learn RC effectively |
