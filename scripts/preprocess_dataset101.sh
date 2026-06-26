#!/bin/bash
set -e

export nnUNet_raw=/mnt/data_storage/nnUNet_raw
export nnUNet_preprocessed=/data/nnUNet_preprocessed
export nnUNet_results=/data/nnUNet_results

cd /data

env -u LD_LIBRARY_PATH \
  nnUNetv2_plan_and_preprocess \
  -d 101 \
  -c 3d_fullres \
  --verify_dataset_integrity
