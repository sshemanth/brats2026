import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import label as cc_label


BASE_DIR = (
    Path.home()
    / "brats-validation/nnUNet_results/Dataset101_BraTSMET/"
      "nnUNetTrainerCoreCavityV3ResEncL__"
      "nnUNetResEncUNetLPlans__3d_fullres"
)

VAL_DIRS = [
    BASE_DIR / "fold_0/validation",
    BASE_DIR / "fold_1/validation",
    BASE_DIR / "fold_2/validation",
    BASE_DIR / "fold_3/validation",
]

GT_DIR = (
    Path.home()
    / "brats-validation/nnUNet_preprocessed/"
      "Dataset101_BraTSMET/gt_segmentations"
)

OUT_JSON = (
    Path.home()
    / "brats-validation/final_results/"
      "resencL_v3_folds0123_rc_threshold_results.json"
)

OUT_CSV = (
    Path.home()
    / "brats-validation/final_results/"
      "resencL_v3_folds0123_rc_threshold_results.csv"
)

# Focused grid around settings that previously worked.
RC_THRESHOLDS = [
    0.10, 0.125, 0.15, 0.175, 0.20,
    0.225, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50
]

MIN_RC_SIZES = [0, 25, 50, 75, 100, 150, 200, 250, 300, 400]

T_WT = 0.50
T_TC = 0.50
T_ET = 0.50


def dice(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return np.nan

    return float(
        2.0 * np.logical_and(pred, gt).sum()
        / (pred.sum() + gt.sum() + 1e-8)
    )


def remove_small_components(mask, min_size):
    if min_size <= 0:
        return mask

    labelled, n_components = cc_label(mask)

    if n_components == 0:
        return mask

    counts = np.bincount(labelled.ravel())
    keep = counts >= min_size
    keep[0] = False

    return keep[labelled]


def load_probs(npz_file):
    with np.load(npz_file) as z:
        if "probabilities" in z:
            probs = z["probabilities"]
        elif "softmax" in z:
            probs = z["softmax"]
        else:
            probs = z[z.files[0]]

    return probs.astype(np.float32)


def make_prediction(probs, rc_threshold, min_rc_size):
    # Probability channels:
    # 0 = WT
    # 1 = TC
    # 2 = ET
    # 3 = RC

    wt = probs[0] > T_WT
    tc = probs[1] > T_TC
    et = probs[2] > T_ET
    rc = probs[3] > rc_threshold

    et = et & wt
    rc = rc & wt
    rc = remove_small_components(rc, min_rc_size)

    # ET and RC are part of TC.
    tc = (tc | et | rc) & wt

    pred = np.zeros(wt.shape, dtype=np.uint8)

    # Correct regions_class_order = [2, 1, 3, 4]
    pred[wt] = 2
    pred[tc] = 1
    pred[et] = 3
    pred[rc] = 4

    return pred


def score_prediction(pred, gt):
    return {
        "WT": dice(
            np.isin(pred, [1, 2, 3, 4]),
            np.isin(gt, [1, 2, 3, 4]),
        ),
        "TC": dice(
            np.isin(pred, [1, 3, 4]),
            np.isin(gt, [1, 3, 4]),
        ),
        "ET": dice(pred == 3, gt == 3),
        "RC": dice(pred == 4, gt == 4),
    }


def nanmean(values):
    valid = [v for v in values if not np.isnan(v)]
    return float(np.mean(valid)) if valid else float("nan")


# Collect only held-out validation predictions.
case_to_npz = {}

for fold, val_dir in enumerate(VAL_DIRS):
    files = sorted(val_dir.glob("*.npz"))
    print(f"Fold {fold}: {len(files)} NPZ files")

    for npz_file in files:
        case = npz_file.stem

        if case in case_to_npz:
            raise RuntimeError(
                f"Duplicate validation case detected across folds: {case}"
            )

        case_to_npz[case] = npz_file

print("Total unique out-of-fold cases:", len(case_to_npz))

if not case_to_npz:
    raise RuntimeError("No NPZ files found.")

configs = []

for rc_threshold in RC_THRESHOLDS:
    for min_rc_size in MIN_RC_SIZES:
        configs.append({
            "t_wt": T_WT,
            "t_tc": T_TC,
            "t_et": T_ET,
            "t_rc": rc_threshold,
            "min_rc_size": min_rc_size,
            "WT_values": [],
            "TC_values": [],
            "ET_values": [],
            "RC_values": [],
            "foreground_values": [],
        })

for index, (case, npz_file) in enumerate(sorted(case_to_npz.items()), 1):
    gt_file = GT_DIR / f"{case}.nii.gz"

    if not gt_file.exists():
        raise FileNotFoundError(f"Missing GT: {gt_file}")

    probs = load_probs(npz_file)
    gt = nib.load(str(gt_file)).get_fdata().astype(np.uint8)

    # NPZ probabilities are generally C,Z,Y,X, while NIfTI is X,Y,Z.
    if gt.shape != probs.shape[1:]:
        gt_transposed = np.transpose(gt, (2, 1, 0))

        if gt_transposed.shape == probs.shape[1:]:
            gt = gt_transposed
        else:
            raise RuntimeError(
                f"{case}: probs={probs.shape[1:]}, "
                f"gt={gt.shape}, transposed={gt_transposed.shape}"
            )

    for config in configs:
        pred = make_prediction(
            probs,
            config["t_rc"],
            config["min_rc_size"],
        )

        scores = score_prediction(pred, gt)

        config["WT_values"].append(scores["WT"])
        config["TC_values"].append(scores["TC"])
        config["ET_values"].append(scores["ET"])
        config["RC_values"].append(scores["RC"])

        config["foreground_values"].append(
            nanmean([
                scores["WT"],
                scores["TC"],
                scores["ET"],
                scores["RC"],
            ])
        )

    if index % 25 == 0:
        print(f"Processed {index}/{len(case_to_npz)}", flush=True)

rows = []

for config in configs:
    rows.append({
        "t_wt": config["t_wt"],
        "t_tc": config["t_tc"],
        "t_et": config["t_et"],
        "t_rc": config["t_rc"],
        "min_rc_size": config["min_rc_size"],
        "WT": nanmean(config["WT_values"]),
        "TC": nanmean(config["TC_values"]),
        "ET": nanmean(config["ET_values"]),
        "RC": nanmean(config["RC_values"]),
        "foreground_mean": nanmean(config["foreground_values"]),
    })

# Two useful rankings:
# 1. Best overall foreground mean
# 2. Best RC Dice
by_foreground = sorted(
    rows,
    key=lambda row: row["foreground_mean"],
    reverse=True,
)

by_rc = sorted(
    rows,
    key=lambda row: row["RC"],
    reverse=True,
)

print("\nTOP 20 BY FOREGROUND MEAN:")
for row in by_foreground[:20]:
    print(json.dumps(row), flush=True)

print("\nTOP 20 BY RC:")
for row in by_rc[:20]:
    print(json.dumps(row), flush=True)

best_foreground = by_foreground[0]
best_rc = by_rc[0]

print("\nBEST OVERALL:")
print(json.dumps(best_foreground, indent=2))

print("\nBEST RC:")
print(json.dumps(best_rc, indent=2))

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_JSON, "w") as f:
    json.dump(
        {
            "evaluation_type": (
                "Pooled out-of-fold validation predictions from folds 0-3"
            ),
            "num_unique_cases": len(case_to_npz),
            "best_by_foreground_mean": best_foreground,
            "best_by_rc": best_rc,
            "all_results_by_foreground_mean": by_foreground,
        },
        f,
        indent=2,
    )

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(by_foreground[0].keys()))
    writer.writeheader()
    writer.writerows(by_foreground)

print("\nSaved JSON:", OUT_JSON)
print("Saved CSV:", OUT_CSV)
