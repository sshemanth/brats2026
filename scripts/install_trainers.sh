#!/bin/bash
set -e

TARGET="/opt/micromamba/lib/python3.12/site-packages/nnunetv2/training/nnUNetTrainer"

echo "Installing custom nnU-Net trainers to: $TARGET"

sudo cp nnunet_trainers/*.py "$TARGET"/
sudo chmod 644 "$TARGET"/nnUNetTrainer*.py
sudo rm -rf "$TARGET"/__pycache__

echo "Installed custom trainers successfully."
