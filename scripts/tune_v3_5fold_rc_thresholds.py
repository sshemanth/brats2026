import json
import csv
import numpy as np
import nibabel as nib
from pathlib import Path

try:
    from scipy.ndimage import label as cc_label
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False


# CHANGE THIS to your 5-fold ensemble validation output folder.
# This folder must contain .npz probability files.
VAL_DIR = Path("/data/final_results/v3_5fold_val_ensemble")

# Ground-truth validation labels.
GT_DIR = Path("/data/nnUNet_preprocessed/Dataset101_BraTSMET/gt_segmentations")

OUT_JSON = Path("/mnt/data_storage/v3_5fold_rc_threshold_tuning_results.json")
OUT_CSV = Path("/mnt/data_storage/v3_5fold_rc_threshold_tuning_results.csv")


def dice(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return np.nan

    return 2 * np.logical_and(pred, gt).sum() / (pred.sum() + gt.sum() + 1e-8)


def remove_small_components(mask, min_size):
    if min_size <= 0 or not SCIPY_OK:
        return mask

    lab, n = cc_label(mask)
    if n == 0:
        return mask

    counts = np.bincount(lab.ravel())
    keep = np.zeros_like(counts, dtype=bool)
    keep[counts >= min_size] = True
    keep[0] = False

    return keep[lab]


def load_probs(npz_file):
    z = np.load(npz_file)
    if "probabilities" in z:
        p = z["probabilities"]
    elif "softmax" in z:
        p = z["softmax"]
    else:
        p = z[z.files[0]]
    return p.astype(np.float32)


def make_pred(p, t_wt, t_tc, t_et, t_rc, min_rc_size):
    wt = p[0] > t_wt
    tc = p[1] > t_tc
    et = p[2] > t_et
    rc = p[3] > t_rc

    et = et & wt
    rc = rc & wt
    rc = remove_small_components(rc, min_rc_size)

    tc = (tc | et | rc) & wt

    pred = np.zeros(wt.shape, dtype=np.uint8)
    pred[wt] = 2
    pred[tc] = 1
    pred[et] = 3
    pred[rc] = 4

    return pred


def score_case(pred, gt):
    return {
        "WT": dice(np.isin(pred, [1, 2, 3, 4]), np.isin(gt, [1, 2, 3, 4])),
        "TC": dice(np.isin(pred, [1, 3, 4]), np.isin(gt, [1, 3, 4])),
        "ET": dice(pred == 3, gt == 3),
        "RC": dice(pred == 4, gt == 4),
    }


def mean_ignore_nan(values):
    values = [v for v in values if not np.isnan(v)]
    if len(values) == 0:
        return np.nan
    return float(np.mean(values))


configs = []
for t_rc in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    for min_rc_size in [0, 50, 100, 150, 200, 300, 500]:
        configs.append({
            "t_wt": 0.50,
            "t_tc": 0.50,
            "t_et": 0.50,
            "t_rc": t_rc,
            "min_rc_size": min_rc_size,
        })


npz_files = sorted(VAL_DIR.glob("*.npz"))
print(f"Found {len(npz_files)} npz files in {VAL_DIR}")

if len(npz_files) == 0:
    raise RuntimeError(f"No .npz files found in {VAL_DIR}")


results = []

for cfg in configs:
    all_scores = []

    for npz_file in npz_files:
        case_id = npz_file.name.replace(".npz", "")
        gt_file = GT_DIR / f"{case_id}.nii.gz"

        if not gt_file.exists():
            print(f"Missing GT for {case_id}, skipping")
            continue

        p = load_probs(npz_file)
        pred = make_pred(
            p,
            cfg["t_wt"],
            cfg["t_tc"],
            cfg["t_et"],
            cfg["t_rc"],
            cfg["min_rc_size"],
        )

        gt = nib.load(str(gt_file)).get_fdata().astype(np.uint8)

        # nnU-Net probabilities are usually Z,Y,X while GT may be X,Y,Z.
        # This was required in your previous tuning.
        if pred.shape != gt.shape:
            gt = np.transpose(gt, (2, 1, 0))

        if pred.shape != gt.shape:
            raise RuntimeError(
                f"Shape mismatch for {case_id}: pred={pred.shape}, gt={gt.shape}"
            )

        all_scores.append(score_case(pred, gt))

    row = dict(cfg)
    for region in ["WT", "TC", "ET", "RC"]:
        row[region] = mean_ignore_nan([s[region] for s in all_scores])

    row["foreground_mean"] = mean_ignore_nan(
        [row["WT"], row["TC"], row["ET"], row["RC"]]
    )

    results.append(row)
    print(row)


best = max(results, key=lambda x: x["foreground_mean"])

print("\nBEST CONFIG:")
print(json.dumps(best, indent=2))

with open(OUT_JSON, "w") as f:
    json.dump({"best": best, "all_results": results}, f, indent=2)

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved JSON: {OUT_JSON}")
print(f"Saved CSV: {OUT_CSV}")
