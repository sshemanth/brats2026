# Experiment 8: Residual Encoder Large (ResEncL) V3

## Name

```text
nnUNetTrainerCoreCavityV3ResEncL
```

## Dataset

```text
Dataset101_BraTSMET
```

## Configuration

```text
3d_fullres
nnUNetResEncUNetLPlans
```

## Goal

Improve brain metastasis segmentation by replacing the standard nnU-Net backbone with the Residual Encoder Large architecture while retaining the lesion-aware multi-region loss.

## Method

- Residual Encoder Large backbone
- Four-region prediction (WT, TC, ET, RC)
- Region-aware asymmetric Tversky + BCE loss
- Deep supervision
- Probability map export for threshold tuning
- Five-fold cross-validation

## Fold 0 Validation

Best validation after RC tuning:

| Metric | Dice |
|---------|------|
| WT | ~0.754 |
| TC | ~0.761 |
| ET | ~0.733 |
| RC | ~0.468 |
| Foreground Mean | ~0.736 |

### Best Post-processing

```text
WT threshold = 0.50
TC threshold = 0.50
ET threshold = 0.50
RC threshold = 0.15
Minimum RC component size = 200 voxels
```

## Conclusion

Residual Encoder Large produced more balanced segmentation than previous architectures and became the primary model for subsequent experiments.

## Decision

Continue training folds 1–4.
