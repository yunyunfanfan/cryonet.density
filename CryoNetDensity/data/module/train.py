"""Paired atomic structures and experimental maps, grouped by crop size."""

import json
import random
from collections import defaultdict
from pathlib import Path

import mrcfile
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

from CryoNetDensity.data.parse.structure import parse_coordinates
from CryoNetDensity.libs.density.density import Grid, source_map


class DensityDataset(Dataset):
    def __init__(self, manifest: Path, split: str):
        self.root = manifest.parent
        with manifest.open() as handle:
            rows = (json.loads(line) for line in handle if line.strip())
            self.records = [row for row in rows if row["split"] == split]
        if not self.records:
            raise ValueError(f"No {split} records in {manifest}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        coords, weights = parse_coordinates(self.root / row["coordinates"])
        x, y, z = row["crop_min_xyz"]
        size, edge = row["crop_size"], row["output_size"]
        if min(x, y, z) < 0 or size < 1 or edge < 8 or edge % 8:
            raise ValueError(f"Invalid crop geometry for {row['target']}")
        with mrcfile.mmap(self.root / row["target"], mode="r", permissive=True) as mrc:
            crop = mrc.data[z : z + size, y : y + size, x : x + size]
            target = torch.from_numpy(np.array(crop, dtype=np.float32, copy=True))
        if target.shape != (size,) * 3:
            raise ValueError(f"Incomplete crop for {row['target']}")
        if size != edge:
            target = F.interpolate(
                target[None, None], size=(edge,) * 3, mode="trilinear", align_corners=False
            )[0, 0]

        # With align_corners=False, interpolation moves the first voxel center.
        voxel = row["voxel_size"]
        spacing = voxel * size / edge
        origin = tuple(
            o + i * voxel + (spacing - voxel) / 2 for o, i in zip(row["origin_xyz"], (x, y, z))
        )
        grid = Grid((edge,) * 3, float(np.float32(spacing)), tuple(map(float, np.float32(origin))))
        return (
            index,
            torch.from_numpy(coords),
            torch.from_numpy(weights),
            row["resolution_angstrom"],
            grid,
            target,
        )


class SizeBatchSampler(Sampler):
    """Each rank receives the same number of single-size batches."""

    def __init__(self, dataset, batch_size, rank, world_size, shuffle, seed):
        self.groups = defaultdict(list)
        for i, row in enumerate(dataset.records):
            self.groups[row["output_size"]].append(i)
        self.batch_size = batch_size
        self.rank, self.world_size = rank, world_size
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0
        count = sum((len(g) + batch_size - 1) // batch_size for g in self.groups.values())
        self.steps = (count + world_size - 1) // world_size

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        sizes = sorted(self.groups)
        if self.shuffle:
            rng.shuffle(sizes)
        batches = []
        n = self.batch_size
        for size in sizes:
            indices = self.groups[size].copy()
            if self.shuffle:
                rng.shuffle(indices)
            indices += [indices[i % len(indices)] for i in range(-len(indices) % n)]
            batches.extend(indices[i : i + n] for i in range(0, len(indices), n))
        if self.shuffle:
            rng.shuffle(batches)
        for i in range(self.rank, self.steps * self.world_size, self.world_size):
            yield batches[i % len(batches)]


def collate_cases(cases):
    # Atom counts differ even for maps with identical dimensions.
    return cases


def prepare_batch(cases, device):
    sources, targets, masks = [], [], []
    resolutions = torch.tensor([c[3] for c in cases], device=device, dtype=torch.float32)
    for (_, coords, weights, _, grid, raw), resolution in zip(cases, resolutions):
        source = source_map(coords.to(device), weights.to(device), resolution, grid)
        target = torch.nan_to_num(raw.to(device), nan=0.0, posinf=0.0, neginf=0.0)
        support = (source > source.max() * 1e-5).float()[None, None]
        support = F.max_pool3d(support, 5, stride=1, padding=2)
        mask = F.avg_pool3d(support, 5, stride=1, padding=2)[0, 0]
        mask = mask / mask.max().clamp_min(1e-8)
        background = target[mask < 0.05]
        centered = target - (background if background.numel() else target).median()
        values = centered[(mask > 0.5) & (centered > 0)]
        if values.numel() < 100:
            values = centered[centered > 0]
        scale = torch.quantile(values, 0.999) if values.numel() else centered.abs().max()
        targets.append((centered / scale.clamp_min(1e-8)).clamp(0.0, 1.0))
        sources.append(source)
        masks.append(mask)
    return (
        torch.stack(sources)[:, None],
        torch.stack(targets)[:, None],
        torch.stack(masks)[:, None],
        resolutions,
    )
