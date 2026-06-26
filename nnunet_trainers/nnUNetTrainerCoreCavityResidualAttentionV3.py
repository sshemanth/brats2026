import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerCoreCavityResidualAttention import (
    nnUNetTrainerCoreCavityResidualAttention,
)


# ==============================================================================
# ASYMMETRIC LOSS FUNCTION FOR FALSE POSITIVE (FP) SUPPRESSION
# ==============================================================================
class AsymmetricRegionTverskyBCELoss(nn.Module):
    """
    Asymmetric combined Tversky and Binary Cross-Entropy loss.
    
    Target Region Mapping:
    - 0: Whole Tumor (WT) -> Labels [1, 2, 3, 4]
    - 1: Tumor Core (TC)   -> Labels [1, 3, 4]
    - 2: Enhancing Tumor (ET) -> Label [3]
    - 3: Residual Cavity (RC)  -> Label [4]

    Primary Objective:
    Heavily penalize and suppress False Positives in the Tumor Core (TC) region
    without degrading True Positive sensitivity elsewhere.
    """

    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

        # 1) Overall Region Importance Weights
        # Emphasizes TC (2.5) and RC (3.0) to focus optimization on difficult sub-regions.
        self.register_buffer(
            "region_weights",
            torch.tensor([1.0, 2.5, 1.2, 3.0], dtype=torch.float32)
        )

        # 2) Tversky Index Hyperparameters
        # Tversky Loss Formula: TP / (TP + alpha * FP + beta * FN)
        # For TC (index 1), alpha is set very high (0.90) and beta very low (0.10).
        # This shifts the focus almost entirely toward penalizing False Positives.
        self.register_buffer(
            "alpha_fp",
            torch.tensor([0.45, 0.90, 0.55, 0.55], dtype=torch.float32)
        )
        self.register_buffer(
            "beta_fn",
            torch.tensor([0.55, 0.10, 0.45, 0.45], dtype=torch.float32)
        )

        # 3) Asymmetric Voxel Weights for BCE Component
        # Configured to penalize background voxels misclassified as TC (bce_neg_weight = 2.50).
        self.register_buffer(
            "bce_pos_weight",
            torch.tensor([1.0, 0.75, 1.0, 3.0], dtype=torch.float32)
        )
        self.register_buffer(
            "bce_neg_weight",
            torch.tensor([1.0, 2.50, 1.25, 0.75], dtype=torch.float32)
        )

    def forward(self, net_output, target):
        target = target.float()

        if net_output.shape != target.shape:
            raise RuntimeError(
                f"Shape mismatch: prediction {net_output.shape}, target {target.shape}. "
                "Expected region-based target with 4 channels."
            )

        c = net_output.shape[1]
        
        # Determine spatial dimensions to pool over dynamically (Works for 2D or 3D)
        reduce_dims = (0,) + tuple(range(2, net_output.ndim))

        # Dynamically move buffers to the processing GPU device
        region_weights = self.region_weights[:c].to(net_output.device)
        alpha_fp = self.alpha_fp[:c].to(net_output.device)
        beta_fn = self.beta_fn[:c].to(net_output.device)
        bce_pos_weight = self.bce_pos_weight[:c].to(net_output.device)
        bce_neg_weight = self.bce_neg_weight[:c].to(net_output.device)

        # Reshape vector buffers into broadcastable tensors for multi-dimensional inputs
        view_shape = (1, c) + (1,) * (net_output.ndim - 2)

        # --- COMPUTE WEIGHTED BINARY CROSS-ENTROPY ---
        bce = F.binary_cross_entropy_with_logits(net_output, target, reduction="none")
        
        # Apply asymmetric voxel-level penalties depending on the ground truth mask status
        voxel_weights = (
            target * bce_pos_weight.view(view_shape)
            + (1.0 - target) * bce_neg_weight.view(view_shape)
        )
        bce_per_region = (bce * voxel_weights).mean(dim=reduce_dims)

        # --- COMPUTE REGION-BASED TVERSKY LOSS ---
        probs = torch.sigmoid(net_output)

        # Compute confusion matrix elements across spatial regions
        tp = (probs * target).sum(dim=reduce_dims)
        fp = (probs * (1.0 - target)).sum(dim=reduce_dims)
        fn = ((1.0 - probs) * target).sum(dim=reduce_dims)

        # Calculate Tversky similarity index utilizing our alpha/beta bounds
        tversky = (tp + self.smooth) / (
            tp + alpha_fp * fp + beta_fn * fn + self.smooth
        )
        tversky_loss = 1.0 - tversky

        # --- METRIC FUSION ---
        # Allocate 75% of total gradient budget to the structural Tversky component
        # to strictly regulate false-positive boundary leaks on specific targets.
        loss_per_region = 0.75 * tversky_loss + 0.25 * bce_per_region

        # Return a normalized weighted sum across all regions
        return (loss_per_region * region_weights).sum() / region_weights.sum()


# ==============================================================================
# NNUNET CUSTOM CONFIGURATION INTERFACE
# ==============================================================================
class nnUNetTrainerCoreCavityResidualAttentionV3(nnUNetTrainerCoreCavityResidualAttention):
    """
    Subclassed V3 nnUNet pipeline introducing stricter background-class containment rules.
    """
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)

        # Lowered patch oversampling rate from V2 (0.75 -> 0.60).
        # This decreases background data masking bias, giving the model more structural 
        # exposure to true background patches during training loops to drop false positives.
        self.oversample_foreground_percent = 0.60

    def _build_loss(self):
        """Builds our custom loss instance wrapped in multi-scale deep supervision wrappers."""
        loss = AsymmetricRegionTverskyBCELoss()

        if self.enable_deep_supervision:
            # Query framework properties to retrieve network resolution reduction maps
            deep_supervision_scales = self._get_deep_supervision_scales()

            # Assign downsampling loss penalties exponentially based on resolution scale reduction
            weights = np.array(
                [1 / (2 ** i) for i in range(len(deep_supervision_scales))],
                dtype=np.float32,
            )
            # Drop structural tracking at the absolute lowest scale to ignore downsampling noise
            weights[-1] = 0
            weights = weights / weights.sum()

            # Pack within the nnUNet loss container wrapper
            loss = DeepSupervisionWrapper(loss, weights)

        return loss
