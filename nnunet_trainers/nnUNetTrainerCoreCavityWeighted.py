import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper


class WeightedRegionDiceBCELoss(nn.Module):
    def __init__(self, region_weights=(1.0, 2.0, 1.0, 3.0), smooth=1e-5):
        super().__init__()
        self.register_buffer(
            "region_weights",
            torch.tensor(region_weights, dtype=torch.float32)
        )
        self.smooth = smooth

    def forward(self, net_output, target):
        target = target.float()

        if net_output.shape != target.shape:
            raise RuntimeError(
                f"Shape mismatch: prediction {net_output.shape}, target {target.shape}. "
                "Expected region-based target with 4 channels."
            )

        c = net_output.shape[1]
        weights = self.region_weights[:c].to(net_output.device)

        reduce_dims = (0,) + tuple(range(2, net_output.ndim))

        bce = F.binary_cross_entropy_with_logits(
            net_output,
            target,
            reduction="none"
        )
        bce_per_region = bce.mean(dim=reduce_dims)

        probs = torch.sigmoid(net_output)
        intersection = (probs * target).sum(dim=reduce_dims)
        denominator = (probs + target).sum(dim=reduce_dims)

        dice_per_region = 1.0 - (
            (2.0 * intersection + self.smooth) /
            (denominator + self.smooth)
        )

        loss_per_region = dice_per_region + bce_per_region
        weighted_loss = (loss_per_region * weights).sum() / weights.sum()

        return weighted_loss


class nnUNetTrainerCoreCavityWeighted(nnUNetTrainer):
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)

        # Increase foreground patch sampling.
        self.oversample_foreground_percent = 0.75

    def _build_loss(self):
        loss = WeightedRegionDiceBCELoss(
            region_weights=(1.0, 2.0, 1.0, 3.0)
        )

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()

            weights = np.array(
                [1 / (2 ** i) for i in range(len(deep_supervision_scales))],
                dtype=np.float32
            )
            weights[-1] = 0
            weights = weights / weights.sum()

            loss = DeepSupervisionWrapper(loss, weights)

        return loss
