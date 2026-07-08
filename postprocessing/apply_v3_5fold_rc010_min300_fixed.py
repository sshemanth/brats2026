import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.ndimage import label as cc_label

PRED_DIR = Path("/data/final_results/v3_5fold_test_ensemble")
OUT_DIR = Path("/data/final_results/v3_5fold_rc010_min300_submission_files_fixed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

T_WT = 0.50
T_TC = 0.50
T_ET = 0.50
T_RC = 0.10
MIN_RC_SIZE = 300

def remove_small_components(mask, min_size):
    lab, n = cc_label(mask)
    if n == 0:
        return mask
    counts = np.bincount(lab.ravel())
    keep = counts >= min_size
    keep[0] = False
    return keep[lab]

def load_probs(npz_file):
    z = np.load(npz_file)
    if "probabilities" in z:
        return z["probabilities"].astype(np.float32)
    if "softmax" in z:
        return z["softmax"].astype(np.float32)
    return z[z.files[0]].astype(np.float32)

def make_pred(p):
    wt = p[0] > T_WT
    tc = p[1] > T_TC
    et = p[2] > T_ET
    rc = p[3] > T_RC

    et = et & wt
    rc = remove_small_components(rc & wt, MIN_RC_SIZE)
    tc = (tc | et | rc) & wt

    pred = np.zeros(wt.shape, dtype=np.uint8)
    pred[wt] = 2
    pred[tc] = 1
    pred[et] = 3
    pred[rc] = 4
    return pred

for i, npz_file in enumerate(sorted(PRED_DIR.glob("*.npz")), 1):
    p = load_probs(npz_file)
    pred = make_pred(p)

    ref_file = PRED_DIR / f"{npz_file.stem}.nii.gz"
    ref = nib.load(str(ref_file))

    if pred.shape != ref.shape:
        pred_t = np.transpose(pred, (2, 1, 0))
        if pred_t.shape == ref.shape:
            pred = pred_t
        else:
            raise RuntimeError(f"Shape mismatch {npz_file.stem}: pred={pred.shape}, ref={ref.shape}")

    out = nib.Nifti1Image(pred.astype(np.uint8), ref.affine, ref.header)
    out.set_data_dtype(np.uint8)
    nib.save(out, str(OUT_DIR / f"{npz_file.stem}.nii.gz"))

    if i % 25 == 0:
        print(f"Processed {i}")

print("Saved to", OUT_DIR)
