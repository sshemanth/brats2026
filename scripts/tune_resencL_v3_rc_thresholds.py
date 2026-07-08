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

VAL_DIR = Path("/home/jupyter/brats-validation/nnUNet_results/Dataset101_BraTSMET/nnUNetTrainerCoreCavityV3ResEncL__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation")
GT_DIR = Path("/home/jupyter/brats-validation/nnUNet_preprocessed/Dataset101_BraTSMET/gt_segmentations")

OUT_JSON = Path("/home/jupyter/brats-validation/final_results/resencL_v3_fold0_rc_threshold_tuning_results.json")
OUT_CSV = Path("/home/jupyter/brats-validation/final_results/resencL_v3_fold0_rc_threshold_tuning_results.csv")

def dice(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return np.nan

    return 2 * np.logical_and(pred, gt).sum() / (pred.sum() + gt.sum() + 1e-8)

def remove_small_components(mask, min_size):
    if min_size <= 0:
        return mask

    if not SCIPY_OK:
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
    # channels:
    # 0 WT = [1,2,3,4]
    # 1 TC = [1,3,4]
    # 2 ET = [3]
    # 3 RC = [4]

    wt = p[0] > t_wt
    tc = p[1] > t_tc
    et = p[2] > t_et
    rc = p[3] > t_rc

    # hierarchy
    et = et & wt
    rc = rc & wt
    rc = remove_small_components(rc, min_rc_size)

    # RC and ET imply TC region
    tc = (tc | et | rc) & wt

    pred = np.zeros(wt.shape, dtype=np.uint8)

    # Correct regions_class_order = [2,1,3,4]
    pred[wt] = 2
    pred[tc] = 1
    pred[et] = 3
    pred[rc] = 4

    return pred

def score_case(pred, gt):
    return {
        "WT": dice(np.isin(pred, [1,2,3,4]), np.isin(gt, [1,2,3,4])),
        "TC": dice(np.isin(pred, [1,3,4]), np.isin(gt, [1,3,4])),
        "ET": dice(pred == 3, gt == 3),
        "RC": dice(pred == 4, gt == 4),
    }

def mean_ignore_nan(values):
    values = [v for v in values if not np.isnan(v)]
    if len(values) == 0:
        return np.nan
    return float(np.mean(values))

configs = []

# Keep WT/TC/ET stable. Tune RC only.
for t_rc in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
    for min_rc_size in [0, 5, 10, 20, 50, 100, 200]:
        configs.append({
            "t_wt": 0.50,
            "t_tc": 0.50,
            "t_et": 0.50,
            "t_rc": t_rc,
            "min_rc_size": min_rc_size,
            "WT": [],
            "TC": [],
            "ET": [],
            "RC": [],
            "foreground_mean": [],
        })

npz_files = sorted(VAL_DIR.glob("*.npz"))
print("NPZ files:", len(npz_files))
print("Configs:", len(configs))
print("scipy connected components:", SCIPY_OK)

for idx, npz_file in enumerate(npz_files, 1):
    case = npz_file.stem
    gt_file = GT_DIR / f"{case}.nii.gz"

    if not gt_file.exists():
        print("Missing GT:", gt_file)
        continue

    p = load_probs(npz_file)

    gt = nib.load(str(gt_file)).get_fdata().astype(np.uint8)

    # probabilities are C,Z,Y,X; NIfTI loads X,Y,Z
    if gt.shape != p.shape[1:]:
        gt_t = np.transpose(gt, (2, 1, 0))
        if gt_t.shape == p.shape[1:]:
            gt = gt_t
        else:
            raise RuntimeError(f"Shape mismatch {case}: probs={p.shape[1:]}, gt={gt.shape}, gt_t={gt_t.shape}")

    for cfg in configs:
        pred = make_pred(
            p,
            cfg["t_wt"],
            cfg["t_tc"],
            cfg["t_et"],
            cfg["t_rc"],
            cfg["min_rc_size"],
        )

        sc = score_case(pred, gt)

        vals = [sc["WT"], sc["TC"], sc["ET"], sc["RC"]]
        fg = mean_ignore_nan(vals)

        cfg["WT"].append(sc["WT"])
        cfg["TC"].append(sc["TC"])
        cfg["ET"].append(sc["ET"])
        cfg["RC"].append(sc["RC"])
        cfg["foreground_mean"].append(fg)

    if idx % 10 == 0:
        print(f"Processed {idx}/{len(npz_files)}")

rows = []

for cfg in configs:
    row = {
        "t_wt": cfg["t_wt"],
        "t_tc": cfg["t_tc"],
        "t_et": cfg["t_et"],
        "t_rc": cfg["t_rc"],
        "min_rc_size": cfg["min_rc_size"],
        "WT": mean_ignore_nan(cfg["WT"]),
        "TC": mean_ignore_nan(cfg["TC"]),
        "ET": mean_ignore_nan(cfg["ET"]),
        "RC": mean_ignore_nan(cfg["RC"]),
        "foreground_mean": mean_ignore_nan(cfg["foreground_mean"]),
    }
    rows.append(row)

rows_sorted = sorted(rows, key=lambda x: x["foreground_mean"], reverse=True)
best = rows_sorted[0]

print("\nTOP 20:")
for r in rows_sorted[:20]:
    print(json.dumps(r))

print("\nBEST:")
print(json.dumps(best, indent=2))

with open(OUT_JSON, "w") as f:
    json.dump({
        "baseline_resencL_v3_fold0": {
            "foreground_mean": 0.6740796611213147,
            "WT": 0.7600683249492646,
            "TC": 0.7683908697996078,
            "ET": 0.7396227974015512,
            "RC": 0.42823665233483504,
        },
        "best": best,
        "all_results": rows_sorted,
    }, f, indent=2)

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
    writer.writeheader()
    writer.writerows(rows_sorted)

print("\nSaved JSON:", OUT_JSON)
print("Saved CSV:", OUT_CSV)
