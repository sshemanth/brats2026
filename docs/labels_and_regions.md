# Labels and Region Definitions

## Dataset

Main dataset:

    Dataset101_BraTSMET

## MRI Modalities

| Channel | Modality | Meaning |
|---:|---|---|
| 0000 | T1 | T1 pre-contrast / t1n |
| 0001 | T1c | T1 post-contrast / t1c |
| 0002 | T2 | T2-weighted / t2w |
| 0003 | FLAIR | T2-FLAIR / t2f |

## Original Labels

| Label | Name | Description |
|---:|---|---|
| 0 | Background | Non-tumor tissue |
| 1 | NETC | Nonenhancing tumor core |
| 2 | SNFH | Surrounding nonenhancing FLAIR hyperintensity |
| 3 | ET | Enhancing tumor |
| 4 | RC | Resection cavity |

## nnU-Net Region Labels

| Region | Original labels included |
|---|---|
| WT | 1, 2, 3, 4 |
| TC | 1, 3, 4 |
| ET | 3 |
| RC | 4 |

## Correct Dataset JSON Labels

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

## Critical Fix

The correct regions_class_order is:

    [2, 1, 3, 4]

Do not use:

    [1, 2, 3, 4]

Using the wrong class order caused incorrect decoding of region predictions, especially for tumor core.

## Correct Region-to-Label Reconstruction

    pred[wt] = 2
    pred[tc] = 1
    pred[et] = 3
    pred[rc] = 4

Reason:

- WT contains all tumor-related labels and is assigned label 2 first.
- TC overwrites WT where tumor core exists and becomes label 1.
- ET overwrites TC where enhancing tumor exists and becomes label 3.
- RC overwrites other regions where resection cavity exists and becomes label 4.
