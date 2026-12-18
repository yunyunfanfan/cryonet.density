"""Train CryoNet.Density on paired structures and experimental maps."""

import argparse
import os
import random
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from CryoNetDensity.data.module.train import (
    DensityDataset,
    SizeBatchSampler,
    collate_cases,
    prepare_batch,
)
from CryoNetDensity.loss.loss import map_loss
from CryoNetDensity.model.model import GeneralBBDM3D


def bridge_inputs(bridge, source, target, indices=None):
    """Sample training states or reuse one deterministic state per validation record."""
    steps = bridge.num_timesteps
    if indices is None:
        if random.random() < 0.1:
            t = torch.full((len(source),), steps - 1, device=source.device)
            return source, source - target, t
        t = torch.randint(steps, (len(source),), device=source.device)
        state, objective = bridge.q_sample(target, source, t)
    else:
        idx = torch.tensor(indices, device=source.device)
        endpoint = idx % 10 == 0
        t = ((idx * 104729 + 17) % steps).masked_fill(endpoint, steps - 1)
        noise = torch.zeros_like(target)
        for field, i in zip(noise, indices):
            if i % 10:
                rng = torch.Generator(device=source.device).manual_seed(17_000_003 + i)
                field.normal_(generator=rng)
        state, objective = bridge.q_sample(target, source, t, noise)
        state[endpoint] = source[endpoint]
        objective[endpoint] = source[endpoint] - target[endpoint]
    return state, objective, t


def batch_loss(bridge, denoiser, cases, device, validation=False):
    source, target, mask, resolution = prepare_batch(cases, device)
    indices = [case[0] for case in cases] if validation else None
    state, objective, t = bridge_inputs(bridge, source, target, indices)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        prediction = denoiser(state, t, source, resolution)
    return map_loss(prediction, objective, state, target, mask)


@torch.no_grad()
def validate(bridge, ema, loader, device):
    total = torch.zeros(2, device=device, dtype=torch.float64)
    for cases in loader:
        loss = batch_loss(bridge, ema, cases, device, validation=True)
        total[0] += loss * len(cases)
        total[1] += len(cases)
    if dist.is_initialized():
        dist.all_reduce(total)
    if not torch.isfinite(total[0]):
        raise FloatingPointError("Non-finite validation loss")
    return (total[0] / total[1]).item()


def main():
    cuda = torch.cuda.is_available()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=3, help="maps per device")
    parser.add_argument("--accumulate", type=int, default=1, help="batches per optimizer step")
    parser.add_argument("--num-workers", type=int, default=2 if cuda else 0)
    parser.add_argument("--seed", type=int, default=20260817)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulate) < 1:
        parser.error("Epochs, batch size and accumulation steps must be positive.")

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)

    def loader(split):
        dataset = DensityDataset(args.manifest, split)
        sampler = SizeBatchSampler(
            dataset, args.batch_size, rank, world, split == "train", args.seed
        )
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collate_cases,
            num_workers=args.num_workers,
            pin_memory=cuda,
            persistent_workers=args.num_workers > 0,
        )

    train_loader, val_loader = loader("train"), loader("validation")
    config = {
        "channels": 1,
        "base_channels": 16,
        "time_dim": 128,
        "num_timesteps": 1000,
        "max_var": 1.0,
        "mt_type": "linear",
        "resolution_conditioning": True,
        "resolution_conditioning_type": "continuous_fourier_film",
        "resolution_value_range": [1.5, 15.0],
        "resolution_fourier_frequencies": [1.0, 2.0, 4.0],
    }
    model = GeneralBBDM3D(**config).to(device)
    denoiser = model.bridge.denoise_fn
    if world > 1:
        denoiser = DistributedDataParallel(denoiser, device_ids=[local] if cuda else None)
    ema = deepcopy(model.bridge.denoise_fn).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=2, threshold=0.002, min_lr=1e-6
    )
    best = float("inf")
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loader.batch_sampler.epoch = epoch
        for step, cases in enumerate(train_loader):
            start = step - step % args.accumulate
            window = min(args.accumulate, len(train_loader) - start)
            update = step + 1 == start + window
            with denoiser.no_sync() if world > 1 and not update else nullcontext():
                loss = batch_loss(model.bridge, denoiser, cases, device)
                (loss / window).backward()
            if update:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for avg, param in zip(ema.parameters(), model.bridge.denoise_fn.parameters()):
                        avg.lerp_(param, 1.0 - 0.999)

        score = validate(model.bridge, ema, val_loader, device)
        scheduler.step(score)
        if rank == 0:
            print(f"Epoch {epoch}/{args.epochs}  validation loss {score:.6f}", flush=True)
            if score < best:
                best = score
                torch.save(
                    {
                        "config": config,
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "ema_denoiser": ema.state_dict(),
                    },
                    args.output_dir / "CryoNet.Density.pt",
                )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
