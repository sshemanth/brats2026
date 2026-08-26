from nnunetv2.experiment_planning.plan_and_preprocess_api import plan_experiment_dataset
from nnunetv2.experiment_planning.experiment_planners.residual_unets.residual_encoder_unet_planners import nnUNetPlannerResEncL

if __name__ == "__main__":
    plans, plans_identifier = plan_experiment_dataset(
        dataset_id=101,
        experiment_planner_class=nnUNetPlannerResEncL,
        gpu_memory_target_in_gb=None,
        preprocess_class_name="DefaultPreprocessor",
        overwrite_target_spacing=None,
        overwrite_plans_name=None,
    )
    print("Created plans:", plans_identifier)
