from nnunetv2.experiment_planning.plan_and_preprocess_api import preprocess_dataset

if __name__ == "__main__":
    preprocess_dataset(
        dataset_id=101,
        plans_identifier="nnUNetResEncUNetLPlans",
        configurations=("3d_fullres",),
        num_processes=(4,),
        verbose=True,
        show_progress_bar=True,
    )
