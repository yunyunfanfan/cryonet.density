from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mrcfile
import numpy as np
import torch


@dataclass
class Grid:
    shape_zyx: tuple[int, int, int]
    voxel_size: float
    origin_xyz: tuple[float, float, float]


def centered_grid(
    coordinates: np.ndarray,
    voxel_size: float = 1.0,
    margin_angstrom: float = 12.0,
) -> Grid:
    lower = coordinates.min(axis=0)
    upper = coordinates.max(axis=0)
    required_span = float(np.max(upper - lower)) + 2.0 * margin_angstrom
    required_voxels = math.ceil(required_span / voxel_size) + 1
    size = max(32, required_voxels)
    size = int(math.ceil(size / 8) * 8)
    center = 0.5 * (lower + upper)
    origin = center - 0.5 * (size - 1) * voxel_size
    return Grid((size, size, size), voxel_size, tuple(float(value) for value in origin))


def render_density_on_grid(
    coordinates_xyz: torch.Tensor,
    atom_weights: torch.Tensor,
    resolution: torch.Tensor,
    grid: Grid,
    atom_chunk_size: int = 512,
    cutoff: float = 1e-5,
) -> torch.Tensor:
    """Render the paper's matched-resolution Gaussian source map."""
    device = coordinates_xyz.device
    dtype = coordinates_xyz.dtype
    shape_xyz = tuple(reversed(grid.shape_zyx))
    origin = torch.tensor(grid.origin_xyz, device=device, dtype=dtype)
    centers = (coordinates_xyz - origin) / grid.voxel_size
    radius = resolution.reshape(()) / (math.pi * grid.voxel_size)
    support = math.ceil(math.sqrt(-math.log(cutoff)) * float(radius.cpu()))
    one_d = torch.arange(-support, support + 1, device=device, dtype=torch.long)
    offsets = torch.stack(torch.meshgrid(one_d, one_d, one_d, indexing="ij"), -1).reshape(-1, 3)
    output = torch.zeros(math.prod(shape_xyz), device=device, dtype=dtype)
    maximum = torch.tensor(shape_xyz, device=device, dtype=torch.long) - 1
    for start in range(0, len(centers), atom_chunk_size):
        current = centers[start : start + atom_chunk_size]
        indices = torch.round(current).long()[:, None, :] + offsets[None, :, :]
        valid = ((indices >= 0) & (indices <= maximum)).all(dim=-1)
        delta = indices.to(dtype) - current[:, None, :]
        values = torch.exp(-delta.square().sum(-1) / radius.square())
        values = values * atom_weights[start : start + atom_chunk_size, None].to(dtype=dtype)
        safe = torch.minimum(torch.maximum(indices, torch.zeros_like(indices)), maximum)
        linear = safe[..., 0] * (shape_xyz[1] * shape_xyz[2])
        linear = linear + safe[..., 1] * shape_xyz[2] + safe[..., 2]
        output = output.scatter_add(0, linear.reshape(-1), (values * valid).reshape(-1))
    return output.reshape(shape_xyz).permute(2, 1, 0).contiguous()


def source_map(coordinates, weights, resolution, grid):
    density = render_density_on_grid(coordinates, weights, resolution, grid)
    positive = density[density > 0]
    if not positive.numel():
        raise ValueError("No density on the requested grid. Check the structure and map origin.")
    scale = torch.quantile(positive, 0.999).clamp_min(1e-8)
    return (density / scale).clamp(0.0, 1.0)


def write_mrc(path: Path, data_zyx: np.ndarray, grid: Grid) -> None:
    data_zyx = np.asarray(data_zyx, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(path, overwrite=True) as handle:
        handle.set_data(data_zyx)
        handle.voxel_size = (grid.voxel_size,) * 3
        handle.header.origin = grid.origin_xyz
        handle.header.mapc = 1
        handle.header.mapr = 2
        handle.header.maps = 3
        handle.header.ispg = 1
        handle.update_header_stats()
