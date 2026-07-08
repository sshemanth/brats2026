import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerCoreCavityV3ResEncL import nnUNetTrainerCoreCavityV3ResEncL


class FinalV4RegionLoss(nn.Module):
    def __init__(self, trainer, smooth=1e-5):
        super().__init__()
        self.trainer = trainer
        self.smooth = smooth

        self.register_buffer("alpha_fp_early", torch.tensor([0.45, 0.70, 0.45, 0.55], dtype=torch.float32))
        self.register_buffer("beta_fn_early",  torch.tensor([0.55, 0.30, 0.55, 0.45], dtype=torch.float32))

        self.register_buffer("alpha_fp_late", torch.tensor([0.45, 0.78, 0.50, 0.65], dtype=torch.float32))
        self.register_buffer("beta_fn_late",  torch.tensor([0.55, 0.22, 0.50, 0.35], dtype=torch.float32))

        self.register_buffer("bce_pos_weight", torch.tensor([1.4, 1.4, 1.7, 2.8], dtype=torch.float32))
        self.register_buffer("bce_neg_weight", torch.tensor([1.0, 1.45, 1.05, 0.75], dtype=torch.float32))

    def forward(self, net_output, target):
        target = target.float()
        if net_output.shape != target.shape:
            raise RuntimeError(f"Shape mismatch: prediction {net_output.shape}, target {target.shape}")

        c = net_output.shape[1]
        device = net_output.device
        reduce_dims = (0,) + tuple(range(2, net_output.ndim))
        view_shape = (1, c) + (1,) * (net_output.ndim - 2)

        epoch = float(getattr(self.trainer, "current_epoch", 0))
        ramp = min(max(epoch / 300.0, 0.0), 1.0)

        early_w = torch.tensor([1.5, 1.8, 1.8, 1.6], dtype=torch.float32, device=device)
        late_w  = torch.tensor([1.2, 2.0, 1.6, 2.8], dtype=torch.float32, device=device)
        region_weights = (1.0 - ramp) * early_w[:c] + ramp * late_w[:c]

        alpha = ((1.0 - ramp) * self.alpha_fp_early[:c] + ramp * self.alpha_fp_late[:c]).to(device)
        beta  = ((1.0 - ramp) * self.beta_fn_early[:c]  + ramp * self.beta_fn_late[:c]).to(device)

        bp = self.bce_pos_weight[:c].to(device)
        bn = self.bce_neg_weight[:c].to(device)

        bce = F.binary_cross_entropy_with_logits(net_output, target, reduction="none")
        voxel_weights = target * bp.view(view_shape) + (1.0 - target) * bn.view(view_shape)
        bce_per_region = (bce * voxel_weights).mean(dim=reduce_dims)

        probs = torch.sigmoid(net_output)
        tp = (probs * target).sum(dim=reduce_dims)
        fp = (probs * (1.0 - target)).sum(dim=reduce_dims)
        fn = ((1.0 - probs) * target).sum(dim=reduce_dims)

        tversky = (tp + self.smooth) / (tp + alpha * fp + beta * fn + self.smooth)
        tversky_loss = 1.0 - tversky

        # Recall pressure for small / weak lesions: penalize FN more when target exists
        target_volume = target.sum(dim=reduce_dims)
        has_region = (target_volume > 0).float()
        recall = (tp + self.smooth) / (tp + fn + self.smooth)
        recall_loss = (1.0 - recall) * has_region

        loss_per_region = (
            0.62 * tversky_loss +
            0.25 * bce_per_region +
            0.13 * recall_loss
        )

        return (loss_per_region * region_weights).sum() / region_weights.sum()


class nnUNetTrainerCoreCavityV4ResEncL(nnUNetTrainerCoreCavityV3ResEncL):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.oversample_foreground_percent = 0.80

    def _build_loss(self):
        loss = FinalV4RegionLoss(self)

        if self.enable_deep_supervision:
            scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(scales))], dtype=np.float32)
            weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)

        return loss
