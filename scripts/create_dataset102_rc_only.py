import json
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk


SRC = Path("/mnt/data_storage/nnUNet_raw/Dataset101_BraTSMET")
DST = Path("/mnt/data_storage/nnUNet_raw/Dataset102_BraTSMET_RC")

(DST / "imagesTr").mkdir(parents=True, exist_ok=True)
(DST / "labelsTr").mkdir(parents=True, exist_ok=True)

# 1. Reuse images with symlinks to save disk
for f in sorted((SRC / "imagesTr").glob("*.nii.gz")):
    out = DST / "imagesTr" / f.name
    if out.exists() or out.is_symlink():
        continue
    try:
        out.symlink_to(f)
    except OSError:
        shutil.copy2(f, out)

# 2. Convert labels: original label 4 -> binary label 1
labels = sorted((SRC / "labelsTr").glob("*.nii.gz"))

rc_cases = 0
total_rc_voxels = 0

for f in labels:
    out = DST / "labelsTr" / f.name

    img = sitk.ReadImage(str(f))
    arr = sitk.GetArrayFromImage(img)

    rc = (arr == 4).astype(np.uint8)

    if rc.sum() > 0:
        rc_cases += 1
        total_rc_voxels += int(rc.sum())

    out_img = sitk.GetImageFromArray(rc)
    out_img.CopyInformation(img)
    sitk.WriteImage(out_img, str(out))

# 3. Write binary dataset.json
src_json = json.load(open(SRC / "dataset.json"))

dataset_json = {
    "channel_names": src_json["channel_names"],
    "labels": {
        "background": 0,
        "resection_cavity": 1
    },
    "numTraining": len(labels),
    "file_ending": ".nii.gz"
}

with open(DST / "dataset.json", "w") as f:
    json.dump(dataset_json, f, indent=4)

print("Created:", DST)
print("numTraining:", len(labels))
print("RC-positive cases:", rc_cases)
print("Total RC voxels:", total_rc_voxels)
print("Done")
