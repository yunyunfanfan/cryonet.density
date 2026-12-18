from __future__ import annotations

import math

import torch
from torch import nn

from .modules.diffusion import ConditionalBrownianBridge
from .modules.unet import TimeConditionedUNet3D


def continuous_resolution_features(
    resolution_angstrom: torch.Tensor,
    value_range: tuple[float, float],
    frequencies: tuple[float, ...],
) -> torch.Tensor:
    """Encode the requested physical resolution with fixed Fourier features."""
    lower, upper = (float(value) for value in value_range)
    values = resolution_angstrom.to(dtype=torch.float32).reshape(-1)
    if not torch.isfinite(values).all():
        raise ValueError("resolution values must be finite")
    if bool(((values < lower - 1e-6) | (values > upper + 1e-6)).any()):
        raise ValueError(f"resolution must lie in [{lower}, {upper}] angstrom")
    unit = ((values - lower) / (upper - lower)).clamp(0.0, 1.0)
    features = [unit.mul(2.0).sub(1.0)]
    for frequency in frequencies:
        angles = 2.0 * math.pi * float(frequency) * unit
        features.extend((angles.sin(), angles.cos()))
    return torch.stack(features, dim=1)


class SourceConditionedUNet3D(nn.Module):
    """Resolution-conditioned shared denoiser used by the released main model."""

    def __init__(
        self,
        channels: int = 1,
        base_channels: int = 16,
        time_dim: int = 128,
        resolution_conditioning: bool = True,
        resolution_conditioning_type: str = "continuous_fourier_film",
        resolution_value_range: tuple[float, float] = (1.5, 15.0),
        resolution_fourier_frequencies: tuple[float, ...] = (1.0, 2.0, 4.0),
    ) -> None:
        super().__init__()
        if channels != 1:
            raise ValueError("the released model requires one density channel")
        if not resolution_conditioning or resolution_conditioning_type != "continuous_fourier_film":
            raise ValueError("the released model requires continuous Fourier-FiLM conditioning")
        self.resolution_conditioning = True
        self.resolution_conditioning_type = resolution_conditioning_type
        self.resolution_value_range = tuple(float(value) for value in resolution_value_range)
        self.resolution_fourier_frequencies = tuple(
            float(value) for value in resolution_fourier_frequencies
        )
        condition_dim = 1 + 2 * len(self.resolution_fourier_frequencies)
        self.unet = TimeConditionedUNet3D(
            in_channels=2,
            out_channels=1,
            base_channels=base_channels,
            time_dim=time_dim,
            condition_dim=condition_dim,
        )

    def forward(
        self,
        state: torch.Tensor,
        timesteps: torch.Tensor,
        source: torch.Tensor,
        resolution_angstrom: torch.Tensor,
    ) -> torch.Tensor:
        if state.shape != source.shape:
            raise ValueError("bridge state and source must have identical shapes")
        values = resolution_angstrom.to(device=state.device, dtype=torch.float32).reshape(-1, 1)
        if values.shape[0] != state.shape[0] or not torch.isfinite(values).all():
            raise ValueError("resolution_angstrom must contain one finite value per map")
        condition = continuous_resolution_features(
            values,
            self.resolution_value_range,
            self.resolution_fourier_frequencies,
        ).to(dtype=state.dtype)
        return self.unet(
            torch.cat((state, source), dim=1),
            timesteps,
            condition_embedding=condition,
        )


class GeneralBBDM3D(nn.Module):
    """CryoNet.Density with a shared denoiser for training and inference."""

    def __init__(
        self,
        channels: int = 1,
        base_channels: int = 16,
        time_dim: int = 128,
        num_timesteps: int = 1000,
        max_var: float = 1.0,
        mt_type: str = "linear",
        resolution_conditioning: bool = True,
        resolution_conditioning_type: str = "continuous_fourier_film",
        resolution_value_range: tuple[float, float] = (1.5, 15.0),
        resolution_fourier_frequencies: tuple[float, ...] = (1.0, 2.0, 4.0),
    ) -> None:
        super().__init__()
        denoiser = SourceConditionedUNet3D(
            channels=channels,
            base_channels=base_channels,
            time_dim=time_dim,
            resolution_conditioning=resolution_conditioning,
            resolution_conditioning_type=resolution_conditioning_type,
            resolution_value_range=resolution_value_range,
            resolution_fourier_frequencies=resolution_fourier_frequencies,
        )
        self.bridge = ConditionalBrownianBridge(
            denoiser,
            num_timesteps=num_timesteps,
            max_var=max_var,
            mt_type=mt_type,
        )

    @torch.no_grad()
    def sample(
        self,
        source: torch.Tensor,
        resolution_angstrom: torch.Tensor,
    ) -> torch.Tensor:
        return self.bridge.sample(source, condition=resolution_angstrom)
