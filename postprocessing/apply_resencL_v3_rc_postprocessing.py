import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.ndimage import label as cc_label

PRED_DIR = Path.home() / "brats-validation/final_results/resencL_v3_fold0_test_raw"
OUT_DIR = Path.home() / "brats-validation/final_results/resencL_v3_fold0_test_rc_tuned"
OUT_DIR.mkdir(parents=True, exist_ok=True)

T_WT = 0.50
T_TC = 0.50
T_ET = 0.50
T_RC = 0.15
MIN_RC_SIZE = 200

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
        p = z["probabilities"]
    elif "softmax" in z:
        p = z["softmax"]
    else:
        p = z[z.files[0]]
    return p.astype(np.float32)

def make_pred(p):
    wt = p[0] > T_WT
    tc = p[1] > T_TC
    et = p[2] > T_ET
    rc = p[3] > T_RC

    et = et & wt
    rc = rc & wt
    rc = remove_small_components(rc, MIN_RC_SIZE)

    tc = (tc | et | rc) & wt

    pred = np.zeros(wt.shape, dtype=np.uint8)
    pred[wt] = 2
    pred[tc] = 1
    pred[et] = 3
    pred[rc] = 4
    return pred

npz_files = sorted(PRED_DIR.glob("*.npz"))
print("NPZ files:", len(npz_files))

for npz_file in npz_files:
    base = npz_file.stem
    ref_nii = PRED_DIR / f"{base}.nii.gz"

    if not ref_nii.exists():
        print("Missing reference nii:", ref_nii)
        continue

    p = load_probs(npz_file)
    pred = make_pred(p)

    ref = nib.load(str(ref_nii))
    pred = np.transpose(pred, (2, 1, 0))
    out = nib.Nifti1Image(pred, ref.affine, ref.header)
    out.set_data_dtype(np.uint8)

    out_path = OUT_DIR / f"{base}.nii.gz"
    nib.save(out, str(out_path))
    print("saved", out_path.name)

print("Done:", OUT_DIR)
