#!/bin/bash
set -e

export nnUNet_raw=/mnt/data_storage/nnUNet_raw
export nnUNet_preprocessed=/data/nnUNet_preprocessed
export nnUNet_results=/data/nnUNet_results

cd /data

for FOLD in 1 2 3 4
do
  echo "Starting V3 fold ${FOLD} at $(date)"

  env -u LD_LIBRARY_PATH \
    nnUNetv2_train 101 3d_fullres ${FOLD} \
    -tr nnUNetTrainerCoreCavityResidualAttentionV3 \
    --npz

  echo "Finished V3 fold ${FOLD} at $(date)"
done
