#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import numpy as np
import SimpleITK as sitk

def main():
    # Setup argument parsing to allow flexibility with input/output paths
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--labels",
        default="/mnt/data_storage/nnUNet_raw/Dataset101_BraTSMET/labelsTr"
    )
    parser.add_argument(
        "--out",
        default="/mnt/data_storage/label_audit.csv"
    )
    args = parser.parse_args()

    labels_dir = Path(args.labels)
    out_csv = Path(args.out)

    # Collect all NIfTI files; sorting ensures consistent processing order
    files = sorted(labels_dir.glob("*.nii.gz"))

    if not files:
        raise RuntimeError(f"No label files found in {labels_dir}")

    # Initialize tracking dictionaries for global summary statistics
    summary_cases = {1: 0, 2: 0, 3: 0, 4: 0}
    summary_voxels = {1: 0, 2: 0, 3: 0, 4: 0}
    invalid_values = []
    rows = []

    # Iterate through each segmentation file to inspect its content
    for i, f in enumerate(files, start=1):
        # Use SimpleITK to efficiently read the NIfTI file
        img = sitk.ReadImage(str(f))
        arr = sitk.GetArrayFromImage(img)

        # Use numpy to find unique values and their frequencies (voxel counts)
        vals, counts = np.unique(arr, return_counts=True)
        d = {int(v): int(c) for v, c in zip(vals, counts)}

        # Create a record for this specific file
        row = {
            "case": f.name.replace(".nii.gz", ""),
            "label1_voxels": d.get(1, 0),
            "label2_voxels": d.get(2, 0),
            "label3_voxels": d.get(3, 0),
            "label4_voxels": d.get(4, 0),
            "unique_values": " ".join(str(v) for v in sorted(d.keys()))
        }
        rows.append(row)

        # Update global counts if the label exists in this file
        for label in [1, 2, 3, 4]:
            vox = d.get(label, 0)
            summary_voxels[label] += vox
            if vox > 0:
                summary_cases[label] += 1

        # Check for unexpected labels (anything other than 0-4)
        for v in d.keys():
            if v not in [0, 1, 2, 3, 4]:
                invalid_values.append((f.name, v))

        # Progress reporting
        if i % 100 == 0:
            print(f"Audited {i}/{len(files)} labels")

    # Export the detailed case-by-case audit to CSV
    with open(out_csv, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Print a summary report to the terminal
    print("\nLabel audit complete")
    print(f"Total label files: {len(files)}")

    for label in [1, 2, 3, 4]:
        print(
            f"Cases with label {label}: {summary_cases[label]} | "
            f"Total voxels: {summary_voxels[label]}"
        )

    print(f"Invalid label values found: {len(invalid_values)}")
    print(f"CSV saved to: {out_csv}")

    # Flag any unexpected label values for manual review
    if invalid_values:
        print("\nFirst invalid values:")
        for item in invalid_values[:20]:
            print(item)

if __name__ == "__main__":
    main()
