#!/usr/bin/env python3

from pathlib import Path
import shutil
import numpy as np
import SimpleITK as sitk

# Define the target file and a secure backup location
label_file = Path("/mnt/data_storage/nnUNet_raw/Dataset101_BraTSMET/labelsTr/BraTS-MET-01094-002.nii.gz")
backup_dir = Path("/mnt/data_storage/label_backups")
backup_dir.mkdir(parents=True, exist_ok=True)

# Create a backup before modifying data; essential for medical imaging
backup_file = backup_dir / label_file.name
shutil.copy2(label_file, backup_file)
print(f"Backup saved: {backup_file}")

# Load the image using SimpleITK, which preserves origin, spacing, and direction
img = sitk.ReadImage(str(label_file))
arr = sitk.GetArrayFromImage(img)

# Print pre-fix statistics to confirm the presence of the invalid label (6)
print("Before fix:")
vals, counts = np.unique(arr, return_counts=True)
for v, c in zip(vals, counts):
    print(int(v), int(c))

# Logical mapping: Reassign invalid label '6' to label '4' (Resection Cavity)
# This assumes '6' was a mislabeled cavity in your specific dataset
arr[arr == 6] = 4

# Convert the modified array back to an ITK image
fixed = sitk.GetImageFromArray(arr.astype(np.uint8))
# Crucial: Copy spatial metadata (affine/header) from the original to the new file
fixed.CopyInformation(img)
# Overwrite the original file with the corrected version
sitk.WriteImage(fixed, str(label_file))

# Verify the changes and report post-fix statistics
print("After fix:")
img2 = sitk.ReadImage(str(label_file))
arr2 = sitk.GetArrayFromImage(img2)
vals2, counts2 = np.unique(arr2, return_counts=True)
for v, c in zip(vals2, counts2):
    print(int(v), int(c))

print("Done: label 6 converted to label 4")
