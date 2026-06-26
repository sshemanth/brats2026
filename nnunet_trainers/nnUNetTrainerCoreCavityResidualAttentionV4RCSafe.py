import torch
from torch import nn
import torch.nn.functional as F

from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerCoreCavityResidualAttention import (
    nnUNetTrainerCoreCavityResidualAttention,
)


class SafeRCFocusedTverskyLogitsLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

        # Region order:
        # 0 WT = [1,2,3,4]
        # 1 TC = [1,3,4]
        # 2 ET = [3]
        # 3 RC = [4]
        self.register_buffer(
            "region_weights",
            torch.tensor([1.0, 1.3, 1.0, 5.0], dtype=torch.float32),
        )

        # Moderate RC recall focus, not extreme.
        self.register_buffer(
            "alpha_fp",
            torch.tensor([0.45, 0.55, 0.50, 0.35], dtype=torch.float32),
        )
        self.register_buffer(
            "beta_fn",
            torch.tensor([0.55, 0.45, 0.50, 0.65], dtype=torch.float32),
        )

        # Stable BCEWithLogits weighting.
        self.register_buffer(
            "bce_pos_weight",
            torch.tensor([1.0, 1.0, 1.0, 4.0], dtype=torch.float32),
        )
        self.register_buffer(
            "bce_neg_weight",
            torch.tensor([1.0, 1.0, 1.0, 1.25], dtype=torch.float32),
        )

    def forward(self, net_output, target):
        if target.ndim == net_output.ndim - 1:
            target = target[:, None]

        target = target.float()
        logits = net_output
        pred = torch.sigmoid(logits)

        dims = tuple(range(2, pred.ndim))

        # Tversky part
        tp = (pred * target).sum(dim=dims)
        fp = (pred * (1.0 - target)).sum(dim=dims)
        fn = ((1.0 - pred) * target).sum(dim=dims)

        alpha = self.alpha_fp.to(logits.device).view(1, -1)
        beta = self.beta_fn.to(logits.device).view(1, -1)

        tversky = (tp + self.smooth) / (
            tp + alpha * fp + beta * fn + self.smooth
        )
        tversky_loss = 1.0 - tversky

        # Avoid empty-region Dice/Tversky explosions.
        # Empty regions are still handled by BCE false-positive penalty.
        target_sum = target.sum(dim=dims)
        region_present = target_sum > 0
        tversky_loss = torch.where(
            region_present,
            tversky_loss,
            torch.zeros_like(tversky_loss),
        )

        # Stable BCE part using logits directly.
        bce_raw = F.binary_cross_entropy_with_logits(
            logits,
            target,
            reduction="none",
        )

        weight_shape = [1, -1] + [1] * (target.ndim - 2)
        bce_pos_weight = self.bce_pos_weight.to(logits.device).view(*weight_shape)
        bce_neg_weight = self.bce_neg_weight.to(logits.device).view(*weight_shape)

        voxel_weights = (
            target * bce_pos_weight
            + (1.0 - target) * bce_neg_weight
        )

        bce = (bce_raw * voxel_weights).mean(dim=dims)

        # Combine
        loss_per_region = 0.70 * tversky_loss + 0.30 * bce
        loss_per_region = torch.nan_to_num(
            loss_per_region,
            nan=0.0,
            posinf=10.0,
            neginf=0.0,
        )

        weights = self.region_weights.to(logits.device).view(1, -1)
        weighted_loss = (loss_per_region * weights).sum(dim=1) / weights.sum()

        return weighted_loss.mean()


class nnUNetTrainerCoreCavityResidualAttentionV4RCSafe(
    nnUNetTrainerCoreCavityResidualAttention
):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        device=torch.device("cuda"),
    ):
        super().__init__(
            plans,
            configuration,
            fold,
            dataset_json,
            device,
        )

        # Keep this moderate. Foreground != RC-specific.
        self.oversample_foreground_percent = 0.75

    def _build_loss(self):
        loss = SafeRCFocusedTverskyLogitsLoss()

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = torch.tensor(
                [1 / (2 ** i) for i in range(len(deep_supervision_scales))],
                dtype=torch.float32,
            )
            weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)

        return loss
