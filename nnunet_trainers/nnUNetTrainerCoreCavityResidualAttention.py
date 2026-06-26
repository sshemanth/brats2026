import pydoc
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

        bce = F.binary_cross_entropy_with_logits(net_output, target, reduction="none")
        bce_per_region = bce.mean(dim=reduce_dims)

        probs = torch.sigmoid(net_output)
        intersection = (probs * target).sum(dim=reduce_dims)
        denominator = (probs + target).sum(dim=reduce_dims)

        dice_per_region = 1.0 - (
            (2.0 * intersection + self.smooth) /
            (denominator + self.smooth)
        )

        loss_per_region = dice_per_region + bce_per_region
        return (loss_per_region * weights).sum() / weights.sum()


def _as_tuple(x, dim):
    if isinstance(x, (list, tuple)):
        return tuple(x)
    return tuple([x] * dim)


class ResidualConvBlock(nn.Module):
    def __init__(
        self,
        conv_op,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        norm_op,
        norm_op_kwargs,
        nonlin,
        nonlin_kwargs,
        conv_bias=True,
        n_convs=2,
    ):
        super().__init__()

        dim = 3 if conv_op == nn.Conv3d else 2
        kernel_size = _as_tuple(kernel_size, dim)
        stride = _as_tuple(stride, dim)
        padding = tuple(k // 2 for k in kernel_size)

        layers = []
        current_in = in_channels

        for i in range(n_convs):
            current_stride = stride if i == 0 else tuple([1] * dim)

            layers.append(
                conv_op(
                    current_in,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=current_stride,
                    padding=padding,
                    bias=conv_bias,
                )
            )
            layers.append(norm_op(out_channels, **norm_op_kwargs))
            layers.append(nonlin(**nonlin_kwargs))

            current_in = out_channels

        self.block = nn.Sequential(*layers)

        needs_projection = in_channels != out_channels or any(s != 1 for s in stride)

        if needs_projection:
            self.proj = conv_op(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                padding=0,
                bias=conv_bias,
            )
            self.proj_norm = norm_op(out_channels, **norm_op_kwargs)
        else:
            self.proj = None
            self.proj_norm = None

        self.final_nonlin = nonlin(**nonlin_kwargs)

    def forward(self, x):
        residual = x
        out = self.block(x)

        if self.proj is not None:
            residual = self.proj_norm(self.proj(residual))

        return self.final_nonlin(out + residual)


class AttentionGate(nn.Module):
    def __init__(
        self,
        conv_op,
        skip_channels,
        gate_channels,
        norm_op,
        norm_op_kwargs,
        nonlin,
        nonlin_kwargs,
    ):
        super().__init__()

        inter_channels = max(skip_channels // 2, 1)

        self.theta_x = conv_op(skip_channels, inter_channels, kernel_size=1, bias=True)
        self.phi_g = conv_op(gate_channels, inter_channels, kernel_size=1, bias=True)
        self.norm = norm_op(inter_channels, **norm_op_kwargs)
        self.nonlin = nonlin(**nonlin_kwargs)
        self.psi = conv_op(inter_channels, 1, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, skip, gate):
        attn = self.theta_x(skip) + self.phi_g(gate)
        attn = self.nonlin(self.norm(attn))
        attn = self.sigmoid(self.psi(attn))
        return skip * attn


class ResidualAttentionUNet(nn.Module):
    def __init__(
        self,
        input_channels,
        output_channels,
        n_stages,
        features_per_stage,
        conv_op,
        kernel_sizes,
        strides,
        n_conv_per_stage,
        n_conv_per_stage_decoder,
        conv_bias,
        norm_op,
        norm_op_kwargs,
        nonlin,
        nonlin_kwargs,
        deep_supervision=True,
    ):
        super().__init__()

        self.deep_supervision = deep_supervision
        self.n_stages = n_stages

        if conv_op == nn.Conv3d:
            conv_transpose_op = nn.ConvTranspose3d
            dim = 3
        elif conv_op == nn.Conv2d:
            conv_transpose_op = nn.ConvTranspose2d
            dim = 2
        else:
            raise RuntimeError(f"Unsupported conv_op: {conv_op}")

        self.encoder = nn.ModuleList()

        in_ch = input_channels
        for s in range(n_stages):
            block = ResidualConvBlock(
                conv_op=conv_op,
                in_channels=in_ch,
                out_channels=features_per_stage[s],
                kernel_size=kernel_sizes[s],
                stride=strides[s],
                norm_op=norm_op,
                norm_op_kwargs=norm_op_kwargs,
                nonlin=nonlin,
                nonlin_kwargs=nonlin_kwargs,
                conv_bias=conv_bias,
                n_convs=n_conv_per_stage[s],
            )
            self.encoder.append(block)
            in_ch = features_per_stage[s]

        self.upconvs = nn.ModuleList()
        self.attention_gates = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.decoder.deep_supervision = deep_supervision
        self.seg_layers = nn.ModuleList()

        for s in range(n_stages - 2, -1, -1):
            low_ch = features_per_stage[s + 1]
            skip_ch = features_per_stage[s]
            stride = _as_tuple(strides[s + 1], dim)

            self.upconvs.append(
                conv_transpose_op(
                    low_ch,
                    skip_ch,
                    kernel_size=stride,
                    stride=stride,
                    bias=conv_bias,
                )
            )

            self.attention_gates.append(
                AttentionGate(
                    conv_op=conv_op,
                    skip_channels=skip_ch,
                    gate_channels=skip_ch,
                    norm_op=norm_op,
                    norm_op_kwargs=norm_op_kwargs,
                    nonlin=nonlin,
                    nonlin_kwargs=nonlin_kwargs,
                )
            )

            self.decoder.append(
                ResidualConvBlock(
                    conv_op=conv_op,
                    in_channels=skip_ch * 2,
                    out_channels=skip_ch,
                    kernel_size=kernel_sizes[s],
                    stride=tuple([1] * dim),
                    norm_op=norm_op,
                    norm_op_kwargs=norm_op_kwargs,
                    nonlin=nonlin,
                    nonlin_kwargs=nonlin_kwargs,
                    conv_bias=conv_bias,
                    n_convs=n_conv_per_stage_decoder[n_stages - 2 - s],
                )
            )

            self.seg_layers.append(
                conv_op(skip_ch, output_channels, kernel_size=1, bias=True)
            )

    def forward(self, x):
        skips = []

        for enc in self.encoder:
            x = enc(x)
            skips.append(x)

        x = skips[-1]
        seg_outputs = []

        for i in range(len(self.decoder)):
            skip = skips[-(i + 2)]
            x = self.upconvs[i](x)

            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(
                    x,
                    size=skip.shape[2:],
                    mode="trilinear" if x.ndim == 5 else "bilinear",
                    align_corners=False,
                )

            gated_skip = self.attention_gates[i](skip, x)
            x = torch.cat((x, gated_skip), dim=1)
            x = self.decoder[i](x)
            seg_outputs.append(self.seg_layers[i](x))

        seg_outputs = seg_outputs[::-1]

        if getattr(self.decoder, "deep_supervision", self.deep_supervision):
            return seg_outputs

        return seg_outputs[0]

    def compute_conv_feature_map_size(self, input_size):
        return np.int64(0)


class nnUNetTrainerCoreCavityResidualAttention(nnUNetTrainer):
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.oversample_foreground_percent = 0.75

    def set_deep_supervision_enabled(self, enabled: bool):
        net = self.network

        if hasattr(net, "_orig_mod"):
            net = net._orig_mod

        if hasattr(net, "deep_supervision"):
            net.deep_supervision = enabled

        if hasattr(net, "decoder"):
            try:
                net.decoder.deep_supervision = enabled
            except Exception:
                pass

    def _build_loss(self):
        loss = WeightedRegionDiceBCELoss(region_weights=(1.0, 2.0, 1.0, 3.0))

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()

            weights = np.array(
                [1 / (2 ** i) for i in range(len(deep_supervision_scales))],
                dtype=np.float32,
            )
            weights[-1] = 0
            weights = weights / weights.sum()

            loss = DeepSupervisionWrapper(loss, weights)

        return loss

    @staticmethod
    def build_network_architecture(
        architecture_class_name,
        arch_init_kwargs,
        arch_init_kwargs_req_import,
        num_input_channels,
        num_output_channels,
        enable_deep_supervision=True,
    ):
        arch_kwargs = dict(arch_init_kwargs)

        for key in arch_init_kwargs_req_import:
            if key in arch_kwargs and isinstance(arch_kwargs[key], str):
                located = pydoc.locate(arch_kwargs[key])
                if located is None:
                    raise RuntimeError(
                        f"Could not locate architecture argument {key}: {arch_kwargs[key]}"
                    )
                arch_kwargs[key] = located

        return ResidualAttentionUNet(
            input_channels=num_input_channels,
            output_channels=num_output_channels,
            n_stages=arch_kwargs["n_stages"],
            features_per_stage=arch_kwargs["features_per_stage"],
            conv_op=arch_kwargs["conv_op"],
            kernel_sizes=arch_kwargs["kernel_sizes"],
            strides=arch_kwargs["strides"],
            n_conv_per_stage=arch_kwargs["n_conv_per_stage"],
            n_conv_per_stage_decoder=arch_kwargs["n_conv_per_stage_decoder"],
            conv_bias=arch_kwargs.get("conv_bias", True),
            norm_op=arch_kwargs["norm_op"],
            norm_op_kwargs=arch_kwargs["norm_op_kwargs"],
            nonlin=arch_kwargs["nonlin"],
            nonlin_kwargs=arch_kwargs["nonlin_kwargs"],
            deep_supervision=enable_deep_supervision,
        )
