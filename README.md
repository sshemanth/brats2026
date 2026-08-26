# Region-Aware Residual Encoder nnU-Net for Multi-Region Brain Metastasis Segmentation

[![BraTS 2026](https://img.shields.io/badge/BraTS-2026-blue)](https://www.synapse.org/brats)
[![nnU-Net v2](https://img.shields.io/badge/nnU--Net-v2-orange)](https://github.com/MIC-DKFZ/nnUNet)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)

A region-aware segmentation framework built on **nnU-Net v2** with a **Residual Encoder U-Net** backbone, developed for the **BraTS 2026 Brain Metastases Segmentation Challenge**. The framework simultaneously predicts four clinically relevant regions — **Whole Tumor (WT)**, **Tumor Core (TC)**, **Enhancing Tumor (ET)**, and **Resection Cavity (RC)** — using a custom asymmetric Tversky–BCE objective, five-fold probability-space ensembling, and inference-time region-consistency refinement.

> 📄 **Paper:** *Region-Aware Residual Encoder nnU-Net for Multi-Region Brain Metastasis Segmentation*
> ✍️ Sri Sai Hemanth Bollepalli — University of Technology Sydney
> 📧 srisaihemanth.bollepalli@student.uts.edu.au

---

## ✨ Highlights

- 🧠 **Multi-region segmentation** of WT, TC, ET, and RC from four co-registered MRI modalities (T1, T1ce, T2, FLAIR)
- ⚖️ **Custom asymmetric Tversky–BCE loss** with per-region weighting to counter severe foreground imbalance, especially for resection cavities
- 🔁 **Five-fold probability-space ensembling** for more robust inference
- 🎯 **Validation-optimized, region-specific thresholding**
- 🧩 **Rule-based post-processing**: logical region-consistency enforcement + connected-component filtering
- 📈 Evaluated on the **official BraTS 2026 validation platform**, with the largest gains observed for resection cavity segmentation

---

## 🏗️ Framework Overview

<p align="center">
  <img src="assets/framework_overview.png" alt="Framework Overview" width="850"/>
</p>

| Stage | Component |
|---|---|
| **Input** | 4-channel MRI: T1W, T1C (T1ce), T2W, FLAIR |
| **Preprocessing** | nnU-Net v2 automatic resampling, normalization, patch sampling |
| **Backbone** | Residual Encoder U-Net (Large configuration) |
| **Loss** | Asymmetric Tversky + weighted BCE, region-specific weighting |
| **Training** | 5-fold cross-validation, deep supervision, foreground oversampling = 0.60 |
| **Inference** | 5-fold probability averaging → region-specific thresholds → consistency rules → component filtering |
| **Output** | Final BraTS label map: `{WT, TC, ET, RC}` |

---

## 📊 Dataset

Experiments use the **BraTS 2026 Brain Metastases (BraTS-METS)** dataset — a retrospective, multi-institutional collection of pre- and post-treatment brain metastasis MRI from eight institutions.

| Split | Cases |
|---|---|
| Training | 1,296 |
| Validation | 179 |
| Test | 303 |

- Modalities: T1W, T1C, T2W, FLAIR (T2W optional since 2025, native or synthetic)
- Reference segmentations: STAPLE fusion + manual refinement + board-certified neuroradiologist approval
- Mix of native-space and SRI24-registered images

> Dataset access requires registration through the official [BraTS Challenge](https://www.synapse.org/brats) portal.

---

## 🧮 Region-Aware Loss

The training objective combines an asymmetric Tversky loss with weighted binary cross-entropy, computed per region and combined with region-specific weights:

```
L_c  = 0.75 · L_Tversky,c + 0.25 · L_BCE,c
L_RA = Σ(w_c · L_c) / Σ(w_c),   c ∈ {WT, TC, ET, RC}
```

**Configured parameters** (order: WT, TC, ET, RC):

| Parameter | WT | TC | ET | RC |
|---|---|---|---|---|
| Region weight `w` | 1.0 | 2.5 | 1.2 | 3.0 |
| False-positive penalty `α` | 0.45 | 0.90 | 0.55 | 0.55 |
| False-negative penalty `β` | 0.55 | 0.10 | 0.45 | 0.45 |
| Positive-voxel BCE weight `u⁺` | 1.0 | 0.75 | 1.0 | 3.0 |
| Negative-voxel BCE weight `u⁻` | 1.0 | 2.50 | 1.25 | 0.75 |

Deep supervision weights across resolution levels: `8/15, 4/15, 2/15, 1/15, 0`.

---

## 🔧 Post-Processing Pipeline

1. **Thresholding** — WT/TC/ET @ 0.50, RC @ 0.45 (validation-optimized)
2. **Region consistency** — ET and RC constrained within WT; ET/RC incorporated into TC to preserve the BraTS hierarchy
3. **Component filtering** — RC components < 100 voxels removed
4. **Label remapping** — converted to BraTS class order `[2, 1, 3, 4]`

---

## 📈 Results

Evaluated on the **official BraTS 2026 validation platform**, compared against the submitted standard nnU-Net baseline (default PlainConvUNet, Dice–BCE loss).

| Region | Method | Instance F1 ↑ | Dice ↑ | NSD ↑ | HD95 (mm) ↓ |
|---|---|---|---|---|---|
| **RC** | Baseline | 0.238 | 0.459 | 0.355 | 137.59 |
| **RC** | **Proposed** | **0.586** | **0.578** | **0.467** | **88.10** |
| **ET** | Baseline | 0.759 | 0.656 | 0.716 | 84.65 |
| **ET** | **Proposed** | **0.814** | **0.698** | **0.768** | **60.21** |
| **TC** | Baseline | 0.744 | 0.659 | 0.711 | 87.10 |
| **TC** | **Proposed** | **0.817** | **0.713** | **0.769** | **60.76** |
| **WT** | Baseline | 0.745 | 0.636 | 0.660 | 87.71 |
| **WT** | **Proposed** | **0.788** | **0.663** | **0.685** | **73.75** |

🏆 **Largest gain: Resection Cavity** — Instance F1 more than doubled (0.238 → 0.586), HD95 reduced by ~36%.

<details>
<summary><b>Small-instance detection (lesions &lt; 27 mm³)</b></summary>

| Region | Baseline F1 | Proposed F1 |
|---|---|---|
| ET | 0.443 | 0.437 |
| TC | 0.436 | 0.442 |
| WT | 0.359 | 0.308 |
| RC | 0.000 | 0.000 |

Gains from the full framework did **not** consistently translate to very small lesions — a noted limitation and direction for future work.
</details>

---

## 🖼️ Qualitative Results

<p align="center">
  <img src="assets/qualitative_results.png" alt="Qualitative Results" width="750"/>
</p>

Representative cases spanning large/complex lesions, multiple lesions, small lesions, and resection cavities — comparing ground truth, baseline, and proposed predictions.

---

## 🚀 Getting Started

### Requirements

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
```

Built on top of [`nnU-Net v2`](https://github.com/MIC-DKFZ/nnUNet). Install the base framework first:

```bash
pip install nnunetv2
```

### Training

```bash
nnUNetv2_plan_and_preprocess -d <DATASET_ID> --verify_dataset_integrity

nnUNetv2_train <DATASET_ID> 3d_fullres <FOLD> \
    -tr RegionAwareResEncTrainer \
    -p nnUNetResEncUNetLPlans
```

### Inference (5-fold ensemble)

```bash
nnUNetv2_predict -i <INPUT_FOLDER> -o <OUTPUT_FOLDER> \
    -d <DATASET_ID> -c 3d_fullres -f 0 1 2 3 4 \
    -tr RegionAwareResEncTrainer -p nnUNetResEncUNetLPlans

python scripts/postprocess.py \
    --pred_dir <OUTPUT_FOLDER> \
    --thresholds 0.50 0.50 0.50 0.45 \
    --min_rc_voxels 100
```

> Adjust dataset IDs, folder paths, and script names to match your repository structure.

---

## ⚙️ Implementation Details

| Setting | Value |
|---|---|
| Architecture | Residual Encoder U-Net (Large) |
| Optimizer | SGD, LR = 0.01, Nesterov momentum = 0.99 |
| Weight decay | 3 × 10⁻⁵ |
| LR schedule | Polynomial decay |
| Epochs | 1000 |
| Batch size | 2 |
| Patch size | 160 × 224 × 192 |
| Foreground oversampling | 0.60 |
| Inference | Sliding window + Gaussian weighting + 3-axis test-time mirroring |
| Hardware | 1× NVIDIA L4 (24 GB), 16 vCPUs, 64 GB RAM |

---

## ⚠️ Limitations

- RC absolute performance remains modest (Instance F1 = 0.586) despite the largest relative gain
- Small-lesion sensitivity (< 27 mm³) did not improve consistently across regions
- No controlled ablation isolating individual framework components
- External generalization beyond the official BraTS validation set is untested
- Fixed loss/threshold hyperparameters across folds; no per-cohort recalibration

---

## 🔭 Future Work

- Component-wise ablation studies
- Improved small-lesion / small-RC sensitivity
- Uncertainty calibration
- External multi-center validation
- Ensemble distillation for efficient single-model inference

---

## 📚 Citation

If you use this work, please cite:

```bibtex
@inproceedings{bollepalli2026regionaware,
  title     = {Region-Aware Residual Encoder nnU-Net for Multi-Region Brain Metastasis Segmentation},
  author    = {Bollepalli, Sri Sai Hemanth},
  booktitle = {BraTS 2026 Brain Metastases Segmentation Challenge},
  year      = {2026},
  institution = {University of Technology Sydney}
}
```

---

## 🙏 Acknowledgements

Built on [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) (Isensee et al., *Nature Methods*, 2021). Evaluated using the official [BraTS 2026 Brain Metastases Challenge](https://www.synapse.org/brats) validation platform and dataset.

---

## 📄 License

This project is released under the [MIT License](LICENSE).
