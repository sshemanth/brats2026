import json
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk


SRC = Path("/mnt/data_storage/nnUNet_raw/Dataset101_BraTSMET")
DST = Path("/mnt/data_storage/nnUNet_raw/Dataset103_BraTSMET_RCpos")

SPLIT_CANDIDATES = [
    Path("/data/nnUNet_preprocessed/Dataset101_BraTSMET/splits_final.json"),
    Path("/mnt/data_storage/nnUNet_preprocessed/Dataset101_BraTSMET/splits_final.json"),
    Path("/data/nnUNet_preprocessed/Dataset102_BraTSMET_RC/splits_final.json"),
]

SPLITS_103_OUT = Path("/mnt/data_storage/scripts/Dataset103_splits_final.json")

split_file = None
for p in SPLIT_CANDIDATES:
    if p.exists():
        split_file = p
        break

if split_file is None:
    raise FileNotFoundError("No usable splits_final.json found")

print("Using split file:", split_file)

if DST.exists():
    shutil.rmtree(DST)

(DST / "imagesTr").mkdir(parents=True, exist_ok=True)
(DST / "labelsTr").mkdir(parents=True, exist_ok=True)

splits = json.load(open(split_file))
fold0 = splits[0]

train_cases = set(fold0["train"])
val_cases = set(fold0["val"])

src_json = json.load(open(SRC / "dataset.json"))

rc_train = []
rc_val = []
rc_all = []
total_rc_voxels = 0

for lab in sorted((SRC / "labelsTr").glob("*.nii.gz")):
    case_id = lab.name.replace(".nii.gz", "")

    img = sitk.ReadImage(str(lab))
    arr = sitk.GetArrayFromImage(img)

    rc = (arr == 4).astype(np.uint8)
    rc_voxels = int(rc.sum())

    if rc_voxels == 0:
        continue

    rc_all.append(case_id)
    total_rc_voxels += rc_voxels

    for ch in range(4):
        src_img = SRC / "imagesTr" / f"{case_id}_{ch:04d}.nii.gz"
        dst_img = DST / "imagesTr" / f"{case_id}_{ch:04d}.nii.gz"

        if not src_img.exists():
            raise FileNotFoundError(src_img)

        try:
            dst_img.symlink_to(src_img)
        except OSError:
            shutil.copy2(src_img, dst_img)

    out_img = sitk.GetImageFromArray(rc)
    out_img.CopyInformation(img)
    sitk.WriteImage(out_img, str(DST / "labelsTr" / lab.name))

    if case_id in train_cases:
        rc_train.append(case_id)
    elif case_id in val_cases:
        rc_val.append(case_id)
    else:
        print("WARNING: case not in split:", case_id)

dataset_json = {
    "channel_names": src_json["channel_names"],
    "labels": {
        "background": 0,
        "resection_cavity": 1
    },
    "numTraining": len(rc_all),
    "file_ending": ".nii.gz"
}

with open(DST / "dataset.json", "w") as f:
    json.dump(dataset_json, f, indent=4)

splits103 = [
    {
        "train": sorted(rc_train),
        "val": sorted(rc_val)
    }
]

with open(SPLITS_103_OUT, "w") as f:
    json.dump(splits103, f, indent=4)

print("Created:", DST)
print("Total RC-positive cases:", len(rc_all))
print("Fold0 RC-positive train:", len(rc_train))
print("Fold0 RC-positive val:", len(rc_val))
print("Total RC voxels:", total_rc_voxels)
print("Split written:", SPLITS_103_OUT)
