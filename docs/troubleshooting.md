# Troubleshooting Notes

## nnU-Net Result Folder Is in Wrong Location

Expected path:

    /data/nnUNet_results/Dataset101_BraTSMET/<trainer>__nnUNetPlans__3d_fullres/

Incorrect path observed:

    /data/nnUNet_results/<trainer>__nnUNetPlans__3d_fullres/

Fix:

    cd /data/nnUNet_results
    mkdir -p Dataset101_BraTSMET
    mv nnUNetTrainerCoreCavityResidualAttentionV3__nnUNetPlans__3d_fullres Dataset101_BraTSMET/

## Validation Fails Because Training Was Stopped Early

Error:

    RuntimeError: Cannot run validation because the training is not finished yet!

Reason:

nnUNetv2_train --val --val_best expects completed training and checkpoint_final.pth.

Solution:

Use nnUNetv2_predict with checkpoint_best.pth.

Example:

    nnUNetv2_predict \
      -i <input_images> \
      -o <output_predictions> \
      -d 101 \
      -c 3d_fullres \
      -f 0 \
      -tr nnUNetTrainerCoreCavityResidualAttentionV3 \
      -chk checkpoint_best.pth \
      --save_probabilities

## GCS Upload Gives 403 Scope Error

Error:

    AccessDeniedException: 403 Provided scope(s) are not authorized

Possible solutions:

1. Use:

    gcloud storage cp <local_file> gs://<bucket>/<path>/

2. If still failing, restart the VM with Storage Read/Write or full Cloud API access scopes.

3. Ensure service account has bucket permission such as:

    Storage Object Admin

## 3d_lowres Is Not Needed

For this project, use:

    3d_fullres

3d_lowres is only needed for cascade-style training and is not required for current V3 training.

## Pseudo Dice Can Be Misleading

Dataset103 showed high pseudo Dice during training, but real full-volume validation was poor.

Conclusion:

Always verify with real prediction + Dice evaluation before accepting an experiment.
