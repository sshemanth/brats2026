#!/usr/bin/env python3

from pathlib import Path
import argparse
import json
import shutil
import sys

# Mapping of Brain Tumor modalities to the 4-digit suffixes required by nnU-Net
MODALITIES = {
    "t1n": "0000",  # pre-contrast T1
    "t1c": "0001",  # post-contrast T1
    "t2w": "0002",  # T2
    "t2f": "0003",  # FLAIR
}

def strip_nii_gz(filename: str) -> str:
    """Removes the .nii.gz extension from filenames for cleaner processing."""
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    return Path(filename).stem

def find_case_dirs(root: Path, require_seg: bool) -> list[Path]:
    """
    Recursively scans the provided root folder for case directories.
    Validates that each case contains all four required image modalities.
    """
    case_dirs = []
    for d in root.rglob("BraTS-MET-*"):
        if not d.is_dir():
            continue

        case = d.name
        # Build list of required files for a valid case
        required = [d / f"{case}-{mod}.nii.gz" for mod in MODALITIES]

        if require_seg:
            required.append(d / f"{case}-seg.nii.gz")

        # Only add the directory if all files exist
        if all(p.exists() for p in required):
            case_dirs.append(d)

    return sorted(case_dirs)

def safe_copy(src: Path, dst: Path):
    """Copies files while ensuring the destination directory exists."""
    if not src.exists():
        raise FileNotFoundError(f"Missing file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

def create_dataset_json(dataset_dir: Path, num_training: int):
    """Generates the mandatory dataset.json file required by nnU-Net."""
    dataset_json = {
        "channel_names": {
            "0": "T1", "1": "T1c", "2": "T2", "3": "FLAIR"
        },
        "labels": {
            "background": 0,
            "whole_tumor": [1, 2, 3, 4],
            "tumor_core": [1, 3, 4],
            "enhancing_tumor": [3],
            "resection_cavity": [4]
        },
        "regions_class_order": [1, 2, 3, 4],
        "numTraining": num_training,
        "file_ending": ".nii.gz"
    }

    out_file = dataset_dir / "dataset.json"
    with open(out_file, "w") as f:
        json.dump(dataset_json, f, indent=4)
    print(f"Created: {out_file}")

def apply_corrected_labels(corrected_root: Path, labels_tr: Path):
    """
    Overwrites initial training labels with 'corrected' versions if they exist.
    Crucial for fixing incomplete ground truth data.
    """
    corrected_files = sorted(corrected_root.rglob("*.nii.gz"))
    print(f"Found corrected label files: {len(corrected_files)}")

    applied = 0
    skipped = 0

    for f in corrected_files:
        base = strip_nii_gz(f.name)
        # Handle variations in naming (e.g., -seg, _seg)
        if base.endswith("-seg"): case = base[:-4]
        elif base.endswith("_seg"): case = base[:-4]
        else: case = base

        target = labels_tr / f"{case}.nii.gz"

        # If a matching label exists in training folder, overwrite it with corrected version
        if target.exists():
            print(f"Applying corrected label: {f.name} -> {target.name}")
            shutil.copy2(f, target)
            applied += 1
        else:
            print(f"WARNING: corrected label has no matching training label: {f}")
            skipped += 1

    print(f"Corrected labels applied: {applied}")
    print(f"Corrected labels skipped: {skipped}")

def verify_pairing(dataset_dir: Path):
    """Ensures that every training label has the required 4 image channels."""
    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"
    
    bad_cases = []
    for label in sorted(labels_tr.glob("*.nii.gz")):
        case = strip_nii_gz(label.name)
        matching = list(images_tr.glob(f"{case}_*.nii.gz"))
        if len(matching) != 4:
            bad_cases.append((case, len(matching)))

    if bad_cases:
        print("\nERROR: Some labels do not have exactly 4 matching images:")
        raise RuntimeError("Image-label pairing failed.")
    print("Image-label pairing check passed.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/mnt/data_storage")
    parser.add_argument("--dataset-id", default="101")
    parser.add_argument("--dataset-name", default="BraTSMET")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    base = Path(args.base)
    # Define source directories based on common BraTS extraction structures
    training_root = base / "extracted" / "training"
    corrected_root = base / "extracted" / "corrected_labels"
    validation_root = base / "extracted" / "validation"

    # Define target directory structure for nnU-Net
    dataset_dir = base / "nnUNet_raw" / f"Dataset{args.dataset_id}_{args.dataset_name}"
    images_tr, labels_tr = dataset_dir / "imagesTr", dataset_dir / "labelsTr"
    images_ts = dataset_dir / "imagesTs"

    # Safety check to prevent accidental overwriting
    if dataset_dir.exists() and not args.overwrite:
        print(f"ERROR: {dataset_dir} already exists. Use --overwrite to replace it.")
        sys.exit(1)

    # Initialize nnU-Net structure
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)
    images_ts.mkdir(parents=True, exist_ok=True)

    # Begin data processing
    train_case_dirs = find_case_dirs(training_root, require_seg=True)
    val_case_dirs = find_case_dirs(validation_root, require_seg=False)

    # 1. Process Training Data
    for case_dir in train_case_dirs:
        case = case_dir.name
        # Copy modalities with nnU-Net suffixing
        for mod, channel in MODALITIES.items():
            safe_copy(case_dir / f"{case}-{mod}.nii.gz", images_tr / f"{case}_{channel}.nii.gz")
        # Copy original label
        safe_copy(case_dir / f"{case}-seg.nii.gz", labels_tr / f"{case}.nii.gz")

    # 2. Overwrite with Corrected Labels
    apply_corrected_labels(corrected_root, labels_tr)

    # 3. Process Validation Data
    for case_dir in val_case_dirs:
        case = case_dir.name
        for mod, channel in MODALITIES.items():
            safe_copy(case_dir / f"{case}-{mod}.nii.gz", images_ts / f"{case}_{channel}.nii.gz")

    # 4. Finalize
    create_dataset_json(dataset_dir, num_training=len(train_case_dirs))
    verify_pairing(dataset_dir)
    print("\nDone. Dataset ready for nnUNetv2_plan_and_preprocess.")

if __name__ == "__main__":
    main()
