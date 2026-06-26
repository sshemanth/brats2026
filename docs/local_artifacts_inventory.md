# Local Artifacts Inventory

This document describes useful local files from /mnt/data_storage and whether they belong in GitHub.

## Files copied into GitHub

### Scripts

Source:

    /mnt/data_storage/scripts/

Copied files:

- audit_labels.py
- fix_invalid_label6.py
- setup_brats_met_dataset.py
- create_dataset102_rc_only.py
- create_dataset103_rc_positive_only.py
- tune_v3_rc_thresholds.py

### Custom nnU-Net trainers

Source:

    /mnt/data_storage/scripts/

Copied files:

- nnUNetTrainerCoreCavityWeighted.py
- nnUNetTrainerCoreCavityResidualAttention.py
- nnUNetTrainerCoreCavityResidualAttentionV3.py
- nnUNetTrainerCoreCavityResidualAttentionV4RCSafe.py
- nnUNetTrainerRCOversample.py

### Small result summaries

Source:

    /mnt/data_storage/final_results/v3_corrected_rc_tuned_fold0/

Copied files:

- v3_rc_threshold_tuning_log.txt
- v3_rc_threshold_tuning_results.csv
- v3_rc_threshold_tuning_results.json

Also copied:

- label_audit.csv

## Files not copied into GitHub

These should remain outside GitHub:

- /mnt/raw_data
- /mnt/data_storage/extracted
- /mnt/data_storage/nnUNet_raw
- /mnt/data_storage/label_backups
- /mnt/data_storage/failed_experiments
- /mnt/data_storage/lost+found

Reason:

These folders may contain medical data, labels, backups, checkpoints, prediction outputs, or system files.
