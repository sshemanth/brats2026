# V3 RC Threshold Tuning

## Goal

Improve resection cavity Dice using probability threshold tuning and connected-component filtering.

## Best Settings

- WT threshold: 0.50
- TC threshold: 0.50
- ET threshold: 0.50
- RC threshold: 0.20
- Minimum RC component size: 200 voxels

## Best Metrics

| Region | Dice |
|---|---:|
| WT | 0.7507 |
| TC | 0.7604 |
| ET | 0.7254 |
| RC | 0.4988 |
| Foreground mean | 0.7349 |

## Decision

Successful. This is the current best result.
