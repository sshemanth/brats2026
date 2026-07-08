# 🗂️ DATASET SPECIFICATION & TAXONOMY
**Target Dataset:** `Dataset101_BraTSMET`

---

## 📻 1. MRI Modalities (Input Channels)
The model ingests four coregistered 3D MRI modalities.

| Channel | Modality | nnU-Net Suffix | Clinical Description |
| :---: | :--- | :--- | :--- |
| **0000** | T1 | `t1n` | T1-weighted pre-contrast |
| **0001** | T1c | `t1c` | T1-weighted post-contrast |
| **0002** | T2 | `t2w` | T2-weighted |
| **0003** | FLAIR | `t2f` | T2-weighted Fluid-Attenuated Inversion Recovery |

---

## 🏷️ 2. Label Topology

### Original Ground Truth Labels
The raw dataset annotations contain the following discrete classes:

| Label | Abbreviation | Description |
| :---: | :--- | :--- |
| **0** | BG | Background (Non-tumor tissue) |
| **1** | NETC | Non-enhancing tumor core |
| **2** | SNFH | Surrounding non-enhancing FLAIR hyperintensity |
| **3** | ET | Enhancing tumor |
| **4** | RC | Resection cavity |

### nnU-Net Region Mapping
To optimize learning, the discrete labels are grouped into overlapping topological regions:

| Region | Acronym | Constituent Original Labels |
| :--- | :---: | :--- |
| **Whole Tumor** | WT | `1, 2, 3, 4` |
| **Tumor Core** | TC | `1, 3, 4` |
| **Enhancing Tumor** | ET | `3` |
| **Resection Cavity** | RC | `4` |

---

## ⚙️ 3. Configuration & Critical Overrides

### Dataset JSON Schema
When configuring the `dataset.json` for nnU-Net, the regions must be explicitly defined using the arrays below.

```json
{
  "labels": {
    "background": 0,
    "whole_tumor": [1, 2, 3, 4],
    "tumor_core": [1, 3, 4],
    "enhancing_tumor": [3],
    "resection_cavity": [4]
  },
  "regions_class_order": [2, 1, 3, 4]
}
```

## ⚙️ Critical Configuration & Reconstruction Logic

### 1. The JSON Override
When defining the `dataset.json` for nnU-Net, the `regions_class_order` array dictates the sequence in which overlapping binary region predictions are resolved into mutually exclusive integer labels.

> ⚠️ **CRITICAL FIX: `regions_class_order`**
> 
> The correct class order must strictly be **`[2, 1, 3, 4]`**.  
> **DO NOT USE `[1, 2, 3, 4]`**. 
> 
> *Reasoning:* Using a standard sequential array (`1-4`) causes fatal decoding errors during inference. It fundamentally corrupts the final output mask because the Tumor Core (TC) and Enhancing Tumor (ET) regions are overwritten in the wrong topological order.

### 2. Region-to-Label Reconstruction Sequence
During inference, the model predicts overlapping binary regions. To reconstruct the final clinical output map, these regions are decoded sequentially based on the `[2, 1, 3, 4]` order. 

The hierarchical overwriting sequence executes exactly as follows:

1. `pred[wt] = 2`
   *(**Whole Tumor** contains all tumor-related labels. It is processed first and assigned label `2`, establishing the outer physical boundary of the entire lesion).*
2. `pred[tc] = 1`
   *(**Tumor Core** is processed second. It overwrites the WT mask wherever the core exists, assigning label `1`).*
3. `pred[et] = 3`
   *(**Enhancing Tumor** is processed third. It overwrites the TC mask wherever active enhancement exists, assigning label `3`).*
4. `pred[rc] = 4`
   *(**Resection Cavity** is processed last. It overrides all preceding regions wherever the physical cavity exists, assigning label `4`).*
