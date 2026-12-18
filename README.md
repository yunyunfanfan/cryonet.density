# CryoNet.Density

<div align="center">

**Resolution-Controllable Cryo-EM Density Generation from Atomic Structures**

[![Paper](https://img.shields.io/badge/Paper-ICLR%202027-blue)](#-citation)

</div>

---

## 📖 Overview

🎉 **Our CryoNet.Density paper has been accepted at ICLR 2027!** Congratulations to the entire team!

**CryoNet.Density** generates a cryo-EM density map from an atomic structure and a requested resolution. A physics-based renderer first converts the atomic coordinates into a density map. A conditional Brownian bridge then transforms this map into an experimental-like density map using a 3D U-Net++ trained on paired structures and experimental maps.

---

## 🎯 Key Features

- 🧬 **Atomic structure input** — Read PDB and mmCIF files directly.
- 🎯 **Resolution control** — Specify the target resolution in angstroms.
- ⚡ **Fast sampling** — Generate a map with one stochastic transition and two denoiser evaluations.

---

## 🖼️ Framework Overview

### Model Architecture

<div align="center">
  <img src="docs/images/cryonet.density_framework.png" alt="CryoNet.Density training framework" width="90%">
</div>

### Inference Process

<div align="center">
  <img src="docs/images/cryonet.density_inference.png" alt="CryoNet.Density inference process" width="90%">
</div>

---

## 🚀 Installation

### 1.1 Create the Conda environment

```bash
conda env create -f cryonet.density_env.yml
conda activate cryonet.density
```

---

## 💻 Usage

### Quick Start

Run the following command from the repository root with your own structure and a trained checkpoint.

```bash
sh ./run.sh ./input.pdb 3.0 ./output
```

### Arguments

- `./input.pdb` — Input atomic structure in PDB or mmCIF format.
- `3.0` — Target resolution in Å, between 1.5 and 15.
- `./output` — Directory for the generated maps and run settings.

### Model Checkpoint

The default checkpoint is `params/CryoNet.Density.pt`. Use `--checkpoint` to specify another path. Inference uses the exponential moving average (EMA) weights and runs on CUDA when available.

```bash
sh ./run.sh ./input.cif 3.0 ./output --checkpoint ./params/CryoNet.Density.pt
```

### Expected Output

- `generated_emmap.mrc` — Generated cryo-EM density map.
- `source_simmap.mrc` — Physically rendered map on the same grid.
- `run.json` — Resolution, grid geometry, sampling settings and random seed.

### Training

Supply a JSON Lines manifest with one structure–map pair per line. Include both training and validation records. Paths may be absolute or relative to the manifest directory. Training data and pretrained weights are not bundled.

| Field | Description |
| --- | --- |
| `split` | `train` or `validation` |
| `coordinates` | Path to the PDB or mmCIF file in the map coordinate frame |
| `target` | Path to the experimental MRC map with standard X, Y, Z axis order |
| `resolution_angstrom` | Reported map resolution in Å |
| `voxel_size` | Isotropic voxel spacing of the original map in Å |
| `origin_xyz` | Coordinates of the first voxel center in Å as `[x, y, z]` |
| `crop_min_xyz` | Zero-based starting voxel indices as `[x, y, z]` |
| `crop_size` | Cubic crop edge length in original voxels |
| `output_size` | Resampled edge length in voxels, a multiple of 8 |

Train on one device with the default settings.

```bash
sh ./run_train.sh ./manifest.jsonl ./params
```

For an effective batch size of 24 on two GPUs, accumulate gradients over four batches of three maps per GPU.

```bash
NPROC_PER_NODE=2 sh ./run_train.sh ./manifest.jsonl ./params --batch-size 3 --accumulate 4
```

Training runs for 100 epochs by default. The checkpoint with the lowest validation loss is saved to `./params/CryoNet.Density.pt` and can be used directly by `run.sh`.

---

## 📁 Project Structure

```text
cryonet.density/
├── CryoNetDensity/
│   ├── data/
│   │   ├── module/train.py
│   │   └── parse/structure.py
│   ├── libs/density/density.py
│   ├── loss/loss.py
│   └── model/
│       ├── model.py
│       └── modules/
│           ├── diffusion.py
│           └── unet.py
├── docs/images/
├── cryonet.density_env.yml
├── main.py
├── run.sh
├── run_train.sh
└── train_v2.py
```

---

## ⚠️ Limitations

The requested resolution controls the spectral bandwidth of the generated map. It does not provide an independent measurement of experimental or local resolution.

---

## 📚 Citation

If you use CryoNet.Density in your research, please cite our paper.

```bibtex
@inproceedings{zhang2027cryonetdensity,
  title     = {From Physics to Experiment: Learning Resolution-Controllable {Cryo-EM} Density with Structured Diffusion},
  author    = {Zhang, Yunjian and Yuan, Lingjia and Xu, Kui and Zhang, Qiangfeng Cliff},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

**Authors** — Yunjian Zhang†, Lingjia Yuan†, Kui Xu†\*, and Qiangfeng Cliff Zhang\*  
† Equal contribution. \* Corresponding authors.

---

<div align="center">

**Made with ❤️ by the CryoNet.Density Team**

</div>
