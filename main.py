"""Generate a cryo-EM density map from an atomic model."""

import argparse
import json
from pathlib import Path

import torch

from CryoNetDensity.data.parse.structure import parse_coordinates
from CryoNetDensity.libs.density.density import centered_grid, source_map, write_mrc
from CryoNetDensity.model.model import GeneralBBDM3D


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coordinates", type=Path, help="PDB or mmCIF structure")
    parser.add_argument("resolution", type=float, help="target resolution in angstroms")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent / "params" / "CryoNet.Density.pt",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=20260817)
    args = parser.parse_args()
    if not 1.5 <= args.resolution <= 15.0:
        parser.error("Resolution must be between 1.5 and 15 Å.")

    device = torch.device(args.device)
    coords, weights = parse_coordinates(args.coordinates)
    grid = centered_grid(coords)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = GeneralBBDM3D(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.bridge.denoise_fn.load_state_dict(checkpoint["ema_denoiser"])
    model.to(device).eval()

    resolution = torch.tensor([args.resolution], device=device)
    source = source_map(
        torch.from_numpy(coords).to(device), torch.from_numpy(weights).to(device), resolution, grid
    )
    torch.manual_seed(args.seed)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        generated = model.sample(source[None, None], resolution)

    output = args.output_dir
    write_mrc(output / "source_simmap.mrc", source.cpu().numpy(), grid)
    write_mrc(output / "generated_emmap.mrc", generated[0, 0].float().cpu().numpy(), grid)
    metadata = {
        "input": args.coordinates.name,
        "resolution_angstrom": args.resolution,
        "voxel_size_angstrom": grid.voxel_size,
        "grid_size": grid.shape_zyx[0],
        "origin_xyz": grid.origin_xyz,
        "seed": args.seed,
        "sampler": "one-transition stochastic Brownian bridge",
        "denoiser_evaluations": 2,
        "source_map": "source_simmap.mrc",
        "generated_map": "generated_emmap.mrc",
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(output / "generated_emmap.mrc")


if __name__ == "__main__":
    main()
