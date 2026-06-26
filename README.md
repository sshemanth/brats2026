# Brain Tumor Segmentation

Custom nnU-Net v2 experimentation for BraTS-MET brain metastasis segmentation with emphasis on resection cavity segmentation.

## Current Best Model

Dataset101_BraTSMET with nnUNetTrainerCoreCavityResidualAttentionV3 and RC threshold tuning.

Best fold0 postprocessed result:

| Region | Dice |
|---|---:|
| WT | 0.7507 |
| TC | 0.7604 |
| ET | 0.7254 |
| RC | 0.4988 |
| Foreground mean | 0.7349 |

Best RC postprocessing:

- WT threshold: 0.50
- TC threshold: 0.50
- ET threshold: 0.50
- RC threshold: 0.20
- Minimum RC component size: 200 voxels
- regions_class_order: [2, 1, 3, 4]

## Repository Contents

- configs: Dataset and postprocessing configs
- docs: Labels, experiments, storage, and troubleshooting notes
- scripts: Dataset setup and training scripts
- nnunet_trainers: Custom nnU-Net trainers
- postprocessing: Threshold tuning and reconstruction utilities
- evaluation: Evaluation utilities
- experiments: Experiment notes
- results: Small result summaries only

Large medical data, checkpoints, predictions, and nnU-Net result folders are not stored in this repository.
