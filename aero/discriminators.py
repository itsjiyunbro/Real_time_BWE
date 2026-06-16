from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


MSDOutput = list[list[torch.Tensor]]


def _wn_conv1d(*args: object, **kwargs: object) -> nn.Conv1d:
    conv = nn.Conv1d(*args, **kwargs)  # Build the raw 1-D convolution.
    return weight_norm(conv)  # Match MelGAN MSD weight-normalized convs.


class NLayerDiscriminator(nn.Module):
    """MelGAN-style single-scale waveform discriminator."""

    def __init__(self, n_layers: int = 4, downsampling_factor: int = 4, ndf: int = 16) -> None:
        super().__init__()  # Initialize the module.
        self.n_layers = n_layers  # Store feature-loss normalization depth.
        layers: list[nn.Module] = []  # Store sequential discriminator blocks.
        layers.append(  # First wide-kernel waveform block.
            nn.Sequential(
                nn.ReflectionPad1d(7),  # Preserve length for kernel 15.
                _wn_conv1d(1, ndf, kernel_size=15),  # Project waveform to hidden channels.
                nn.LeakyReLU(0.2, inplace=True),  # Apply MelGAN negative slope.
            )
        )

        in_channels = ndf  # Track input channels for downsampling blocks.
        for layer_idx in range(1, n_layers + 1):  # Add grouped stride blocks.
            out_channels = min(in_channels * downsampling_factor, 1024)  # Grow channels up to 1024.
            groups = downsampling_factor**layer_idx  # Use MelGAN grouped convolution schedule.
            layers.append(
                nn.Sequential(
                    _wn_conv1d(
                        in_channels,
                        out_channels,
                        kernel_size=downsampling_factor * 10 + 1,
                        stride=downsampling_factor,
                        padding=downsampling_factor * 5,
                        groups=groups,
                    ),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
            in_channels = out_channels  # Feed current width to the next block.

        layers.append(  # Add post-downsampling refinement block.
            nn.Sequential(
                _wn_conv1d(in_channels, 1024, kernel_size=5, padding=2),  # Refine discriminator features.
                nn.LeakyReLU(0.2, inplace=True),  # Apply MelGAN activation.
            )
        )
        layers.append(_wn_conv1d(1024, 1, kernel_size=3, padding=1))  # Produce final logits.
        self.layers = nn.ModuleList(layers)  # Register all blocks.

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []  # Store intermediate maps and final logits.
        for layer in self.layers:  # Run each discriminator block.
            x = layer(x)  # Update feature map.
            features.append(x)  # Keep this map for hinge/feature losses.
        return features  # Final item is the discriminator logits.


class MultiScaleDiscriminator(nn.Module):
    """Three-scale MelGAN MSD over HR waveform samples."""

    def __init__(self, num_D: int = 3, n_layers: int = 4, downsampling_factor: int = 4, ndf: int = 16) -> None:
        super().__init__()  # Initialize the module.
        self.num_D = num_D  # Store number of discriminators.
        self.n_layers = n_layers  # Store feature-loss normalization depth.
        self.discriminators = nn.ModuleList(  # Build independent scale discriminators.
            NLayerDiscriminator(n_layers=n_layers, downsampling_factor=downsampling_factor, ndf=ndf)
            for _ in range(num_D)
        )
        self.pool = nn.AvgPool1d(4, stride=2, padding=1, count_include_pad=False)  # Downsample between scales.

    def forward(self, x: torch.Tensor) -> MSDOutput:
        if x.dim() == 2:  # Accept [B,T] waveforms.
            x = x.unsqueeze(1)  # Convert to [B,1,T].
        if x.dim() != 3 or x.shape[1] != 1:  # Validate waveform shape.
            raise ValueError(f"Expected waveform [B,T] or [B,1,T], got {tuple(x.shape)}")

        outputs: MSDOutput = []  # Store outputs for each scale.
        for idx, discriminator in enumerate(self.discriminators):  # Run all scales.
            outputs.append(discriminator(x))  # Store this scale's feature maps.
            if idx != len(self.discriminators) - 1:  # Downsample before the next scale.
                x = self.pool(x)  # Reduce temporal resolution.
        return outputs  # Return nested scale/layer outputs.


def build_discriminator(config: dict) -> MultiScaleDiscriminator:
    cfg = dict(config)  # Copy config to avoid caller mutation.
    name = cfg.pop("name", "msd_melgan")  # Read discriminator name.
    if name != "msd_melgan":  # Keep only the official current discriminator.
        raise ValueError("Only discriminator.name='msd_melgan' is supported.")
    return MultiScaleDiscriminator(**cfg)  # Build MelGAN MSD.


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():  # Visit every trainable tensor.
        parameter.requires_grad_(enabled)  # Toggle gradient tracking.


def discriminator_hinge_loss(real_outputs: MSDOutput, fake_outputs: MSDOutput) -> tuple[torch.Tensor, dict[str, float]]:
    real_loss = real_outputs[0][-1].new_tensor(0.0)  # Initialize real hinge loss.
    fake_loss = real_outputs[0][-1].new_tensor(0.0)  # Initialize fake hinge loss.
    for real_scale, fake_scale in zip(real_outputs, fake_outputs):  # Sum across scales.
        real_logits = real_scale[-1]  # Read real final logits.
        fake_logits = fake_scale[-1]  # Read fake final logits.
        real_loss = real_loss + F.relu(1 - real_logits).mean()  # Penalize low real scores.
        fake_loss = fake_loss + F.relu(1 + fake_logits).mean()  # Penalize high fake scores.
    total = real_loss + fake_loss  # Combine discriminator hinge terms.
    return total, {
        "disc_total": float(total.detach().cpu()),
        "disc_real": float(real_loss.detach().cpu()),
        "disc_fake": float(fake_loss.detach().cpu()),
    }


def generator_hinge_loss(fake_outputs: MSDOutput) -> torch.Tensor:
    total = fake_outputs[0][-1].new_tensor(0.0)  # Initialize generator adversarial loss.
    for fake_scale in fake_outputs:  # Sum across scales.
        total = total - fake_scale[-1].mean()  # Push fake logits upward.
    return total  # Return summed generator hinge loss.


def feature_matching_loss(
    real_outputs: MSDOutput,
    fake_outputs: MSDOutput,
    n_layers: int,
    num_D: int,
) -> torch.Tensor:
    scale_weight = 1.0 / num_D  # Average contribution across discriminators.
    feature_weight = 4.0 / (n_layers + 1)  # Match official MelGAN feature scaling.
    total = fake_outputs[0][0].new_tensor(0.0)  # Initialize feature matching loss.
    for real_scale, fake_scale in zip(real_outputs, fake_outputs):  # Compare each scale.
        for real_feature, fake_feature in zip(real_scale[:-1], fake_scale[:-1]):  # Skip final logits.
            total = total + scale_weight * feature_weight * F.l1_loss(fake_feature, real_feature.detach())
    return total  # Return internally scaled feature loss.
