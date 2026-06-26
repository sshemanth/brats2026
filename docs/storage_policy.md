# Storage Policy

This repository is for code, configuration, experiment notes, and small result files only.

## Files Allowed in GitHub

| Type | Examples |
|---|---|
| Python code | trainers, scripts, evaluation utilities |
| Shell scripts | preprocessing and training scripts |
| Config files | dataset JSON, postprocessing JSON |
| Documentation | README, docs, experiment notes |
| Small results | CSV or JSON summary metrics |

## Files Not Allowed in GitHub

Do not commit:

    *.nii
    *.nii.gz
    *.pth
    *.pt
    *.ckpt
    *.npz
    *.pkl
    *.npy
    nnUNet_raw/
    nnUNet_preprocessed/
    nnUNet_results/
    imagesTr/
    imagesTs/
    labelsTr/
    gt_segmentations/

## Store Large Files in Google Cloud Storage

Use GCS for:

- Raw MRI data
- nnU-Net preprocessed data
- Model checkpoints
- Prediction outputs
- Probability maps
- Full validation outputs
- Failed experiment backups

## Recommended Bucket Layout

    gs://<bucket>/final_results/v3_corrected_fold0/
    gs://<bucket>/final_results/v3_corrected_rc_tuned_fold0/
    gs://<bucket>/failed_experiments/v4_rcsafe_fold0/
    gs://<bucket>/failed_experiments/dataset102_rc_only_zero_dice_fold0/
    gs://<bucket>/failed_experiments/dataset103_rcpos_failed_fold0/

## Local Storage Rule

Before deleting any local failed experiment:

1. Create a small essential backup.
2. Upload it to GCS.
3. Verify it exists in the bucket.
4. Delete only failed local heavy files.
5. Never delete Dataset101 raw, Dataset101 preprocessed data, or current best V3 files unless backed up.
