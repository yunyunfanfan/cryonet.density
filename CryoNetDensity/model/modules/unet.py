from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        scale = math.log(10000.0) / max(half - 1, 1)
        frequencies = torch.exp(
            torch.arange(half, device=timesteps.device, dtype=torch.float32) * -scale
        )
        angles = timesteps.float()[:, None] * frequencies[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
        if self.dimension % 2:
            embedding = F.pad(embedding, (0, 1))
        return embedding


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class TimeResidualConvBlock(nn.Module):
    def __init__(
        self, in_channels: int, mid_channels: int, out_channels: int, time_dim: int
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, mid_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(_group_count(mid_channels), mid_channels)
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv3d(mid_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.time_affine = nn.Linear(time_dim, out_channels * 2)
        self.act2 = nn.SiLU()
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        if self.training and x.is_cuda:
            return checkpoint(self._block, x, time_embedding, use_reentrant=False)
        return self._block(x, time_embedding)

    def _block(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        hidden = self.act1(self.norm1(self.conv1(x)))
        hidden = self.norm2(self.conv2(hidden))
        scale, shift = self.time_affine(time_embedding).chunk(2, dim=1)
        hidden = hidden * (1.0 + scale[:, :, None, None, None])
        hidden = hidden + shift[:, :, None, None, None]
        return self.act2(hidden + residual)


class TimeConditionedUNet3D(nn.Module):
    """Four-scale 3-D U-Net++ used by the CryoNet.Density main model."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_channels: int,
        time_dim: int,
        condition_dim: int,
    ) -> None:
        super().__init__()
        self.condition_dim = condition_dim
        channels = [base_channels * factor for factor in (1, 2, 4, 8)]
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.condition_mlp = nn.Sequential(nn.SiLU(), nn.Linear(condition_dim, time_dim))

        def block(a, b, c):
            return TimeResidualConvBlock(a, b, c, time_dim)

        self.conv0_0 = block(in_channels, channels[0], channels[0])
        self.conv1_0 = block(channels[0], channels[1], channels[1])
        self.conv0_1 = block(channels[0] + channels[1], channels[0], channels[0])
        self.conv2_0 = block(channels[1], channels[2], channels[2])
        self.conv1_1 = block(channels[1] + channels[2], channels[1], channels[1])
        self.conv0_2 = block(channels[0] * 2 + channels[1], channels[0], channels[0])
        self.conv3_0 = block(channels[2], channels[3], channels[3])
        self.conv2_1 = block(channels[2] + channels[3], channels[2], channels[2])
        self.conv1_2 = block(channels[1] * 2 + channels[2], channels[1], channels[1])
        self.conv0_3 = block(channels[0] * 3 + channels[1], channels[0], channels[0])
        self.final = nn.Conv3d(channels[0], out_channels, 1)
        self.down0 = nn.Conv3d(channels[0], channels[0], 3, 2, 1)
        self.down1 = nn.Conv3d(channels[1], channels[1], 3, 2, 1)
        self.down2 = nn.Conv3d(channels[2], channels[2], 3, 2, 1)

    @staticmethod
    def _up(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=target.shape[-3:], mode="nearest")

    def _down(self, x: torch.Tensor, level: int) -> torch.Tensor:
        return (self.down0, self.down1, self.down2)[level](x)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        condition_embedding: torch.Tensor,
    ) -> torch.Tensor:
        if condition_embedding.shape != (x.shape[0], self.condition_dim):
            raise ValueError("invalid resolution-conditioning shape")
        time_embedding = self.time_mlp(timesteps)
        time_embedding = time_embedding + self.condition_mlp(condition_embedding)

        x0_0 = self.conv0_0(x, time_embedding)
        x1_0 = self.conv1_0(self._down(x0_0, 0), time_embedding)
        x2_0 = self.conv2_0(self._down(x1_0, 1), time_embedding)
        x3_0 = self.conv3_0(self._down(x2_0, 2), time_embedding)
        x0_1 = self.conv0_1(torch.cat((x0_0, self._up(x1_0, x0_0)), 1), time_embedding)
        x1_1 = self.conv1_1(torch.cat((x1_0, self._up(x2_0, x1_0)), 1), time_embedding)
        x2_1 = self.conv2_1(torch.cat((x2_0, self._up(x3_0, x2_0)), 1), time_embedding)
        x0_2 = self.conv0_2(torch.cat((x0_0, x0_1, self._up(x1_1, x0_0)), 1), time_embedding)
        x1_2 = self.conv1_2(torch.cat((x1_0, x1_1, self._up(x2_1, x1_0)), 1), time_embedding)
        x0_3 = self.conv0_3(torch.cat((x0_0, x0_1, x0_2, self._up(x1_2, x0_0)), 1), time_embedding)
        return self.final(x0_3)
