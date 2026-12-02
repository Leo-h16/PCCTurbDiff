# PCCTurbDiff

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Physics-constrained conditional diffusion for 3D turbulence flow generation.

This repository contains research code for training and evaluating conditional
denoising diffusion models on 3D OpenFOAM large-eddy-simulation (LES) data. It
supports turbulence generation, regression baselines (TFNet, DilResNet), physical
constraints (divergence loss / projection), multi-seed experiment sweeps, and
distributed evaluation.

> **Status:** research code. The training/evaluation pipelines are functional, but
> the project is not packaged as a production library yet. Expect rough edges and
> cluster-specific defaults (SLURM, absolute data paths, GPU indices).

## Features

- Conditional diffusion model for 3D velocity/pressure fields with mesh and
  cell-type conditioning.
- Regression baselines: TFNet and DilResNet.
- Physics-informed losses (divergence, optional projection) and noise boundary
  conditions.
- Hydra-based configuration with experiment presets and multi-seed sweeps.
- PyTorch Lightning training with W&B logging, checkpointing, early stopping, and
  time-limited training.
- HDF5 data pipeline for OpenFOAM LES cases with grid embeddings and obstacle
  meshes.
- Evaluation metrics: TKE, TKE spectra, Wasserstein distances, divergence/curl,
  and runtime measurements.
- SLURM launcher support via `hydra-submitit-launcher`.

## Repository layout

```text
.
├── train.py                 # Hydra entry point for training
├── config/                  # Hydra configs (data/, model/, experiments)
├── turbdiff/                # Main package: data, models, metrics, callbacks
├── diffusion_net/           # Vendored mesh/diffusion-network operators (MIT)
├── scripts/                 # Data preparation and evaluation CLIs
│   └── les-template/        # OpenFOAM case template
├── justfile                 # Convenience recipes (OpenFOAM via udocker)
├── metrics.json             # Example evaluation summary
└── LICENSE                  # MIT
```

## Requirements

- Python **3.10+** (the code uses `match` statements and `X | None` unions).
- PyTorch **2.0+** and PyTorch Lightning **2.0+**.
- A CUDA-capable GPU for training/evaluation (CPU execution is possible but slow).
- Optional: OpenFOAM 10 (for generating LES data), `udocker`/Docker.
- Optional: `igl` (libigl) for all-pairs geodesic distances
  (`conda install -c conda-forge igl`).

All Python dependencies are declared in [`pyproject.toml`](pyproject.toml) and
mirrored in [`requirements.txt`](requirements.txt).

## Installation

```bash
git clone https://github.com/Leo-h16/PCCTurbDiff.git
cd PCCTurbDiff

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install PyTorch with the CUDA version matching your driver, e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Editable install of the project
pip install -e .

# Optional extras
pip install -e ".[data]"    # OpenFOAM/HDF5 data preparation scripts
pip install -e ".[slurm]"   # SLURM launcher support
pip install -e ".[dev]"     # linting/formatting/testing tools
```

If you prefer a plain requirements file:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # development tools
```

## Data

### Expected layout

The data module expects one HDF5 file per case:

```text
<data.root>/
├── stats.pickle                 # dataset statistics (required)
├── train/
│   ├── <case-a>/data.h5
│   ├── <case-a>/<case-a>.stl    # optional obstacle mesh
│   └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

`<data.root>` is configured by `data.root` (default `/data1/turbdiff/shapes`)
and can be overridden on the command line:

```bash
python train.py data.root=/path/to/dataset
```

### HDF5 schema

Each `data.h5` is read with the following layout (shapes use `T` time steps and
`N` cells):

| Path | Shape | Description |
| --- | --- | --- |
| `data/times` | `[T]` | Simulation times (float32) |
| `data/u` | `[T, N, 3]` | Velocity field |
| `data/p` | `[T, N]` | Pressure field |
| `data/k` | `[T, N]` | Turbulent kinetic energy (optional) |
| `data/nut` | `[T, N]` | Turbulent viscosity (optional) |
| `grid/cell_counts` | `[3]` | Padded grid dimensions |
| `grid/cell_idx` | `[N]` | Flattened indices of active cells |
| `grid/cell_type` | `[N]` | Cell type tags (fluid, inlet, outlet, obstacle, ...) |
| `geometry/bounding_box` | `[3]` | Physical domain size |
| `geometry/cell_counts` | `[3]` | Unpadded cell counts |
| `physical` (attrs) | scalar | `nu` (molecular viscosity) |

Additional artifacts:

- `stats.pickle`: normalisation statistics produced by
  `scripts/dataset-stats.py`.
- `regions.npz`: homogeneous-region assignments produced by
  `scripts/homogeneous-regions.py` (used by the Wasserstein metric).
- `numgrids.pickle`: Lebedev quadrature grids produced by
  `scripts/save-numgrid-grids.py` (used by the TKE spectrum metric).
- `<case>.stl`: optional obstacle mesh used for mesh conditioning.

### Preparing data from OpenFOAM

The `justfile` wraps the OpenFOAM/Docker workflow:

```bash
just of-docker                 # pull/create the OpenFOAM 10 image
just of-solve case=path/to/case
just postprocess case=path/to/case
```

`postprocess` runs `scripts/foam2h5.py`, `scripts/grid-embedding.py`,
`scripts/homogeneous-regions.py`, and `scripts/mean-flow.py`. Dataset statistics
and the quadrature grids can be generated with:

```bash
scripts/dataset-stats.py <data.root>
scripts/save-numgrid-grids.py
```

## Training

Train with the default config (`config/train.yaml`, `data=shapes`,
`model=diffusion`):

```bash
python train.py seed=1234 data.root=/path/to/dataset wandb.mode=disabled
```

Useful overrides:

| Override | Description |
| --- | --- |
| `seed=<int>` | RNG seed; `~` (default) draws a random seed |
| `data.root=<path>` | Dataset root |
| `data=shapes`, `data=shapes-seq`, `data=regression` | Data config group |
| `model=diffusion`, `model=tfnet`, `model=dilresnet` | Model config group |
| `checkpoint_root=<path>` | Directory for checkpoints (default `./checkpoints`) |
| `results_dir=<path>` | Directory for test metrics |
| `samples_root=<path>` | Directory for generated HDF5 samples |
| `wandb.mode` (`online`, `offline`, `disabled`) | W&B mode |
| `wandb.project=<name>` | W&B project |
| `wandb.group=<name>` | W&B group / experiment name |
| `trainer.devices=<n>` | Number of GPUs |
| `model.mesh_ckpt_path=<path>` | Pretrained mesh encoder checkpoint |
| `compile=<mode>` | Enable `torch.compile` (e.g. `default`) |
| `train_limit=24h` | Wall-clock training limit |

Experiment presets are available as Hydra config names:

```bash
python train.py --config-name shapes_experiment ...
python train.py --config-name shapes_regression_experiment ...
python train.py --config-name shapes_lr_sweep ...
```

### Multi-seed experiments

```bash
scripts/run_seed_experiment.sh \
  --name my-experiment \
  --checkpoint-root /path/to/checkpoints \
  --seeds 1234,5678,9012 \
  --train-gpus 0,1,2,3 \
  --eval-gpu 0 \
  -- data.root=/path/to/dataset
```

`--seeds` is required. The script trains one process per seed, then evaluates the
best checkpoint and writes `seed_<seed>.json` plus `summary.json`/`summary.csv`.

### SLURM

Hydra's submitit launcher is configured in
`config/hydra/launcher/slurm.yaml`. Install the optional dependencies first:

```bash
pip install -e ".[slurm]"
```

Then use Hydra's multirun with the SLURM launcher (see the config for partition,
QOS, and resource settings).

## Evaluation

Evaluate a checkpoint and store generated samples plus metrics:

```bash
python scripts/eval_ckpt.py \
  --seed 1234 \
  --results-dir results/metrics \
  checkpoints/seed_1234/best.ckpt \
  samples/seed_1234.h5
```

Other evaluation entry points:

| Script | Purpose |
| --- | --- |
| `scripts/eval_ckpt.py` | Sample a checkpoint and compute metrics |
| `scripts/eval_samples.py` | Evaluate existing sample files |
| `scripts/evaluate-with-precision.py` | Compare matmul precision settings |
| `scripts/evaluate-from-initial.py` | Roll out from the first sample |
| `scripts/evaluate-rollout22.py` | DilResNet-22 rollout evaluation |
| `scripts/evaluate-runtime.py` | Measure sampling runtime |
| `scripts/visualize-generated-samples.py` | Plot samples against LES references |

Most evaluation scripts require `--seed`; see `--help` for positional arguments
and overrides. Metrics are written as JSON/CSV summaries in `--results-dir`.

## Configuration

Configurations are composed with [Hydra](https://hydra.cc/):

- `config/train.yaml`: default experiment (data, model, trainer, W&B).
- `config/data/*.yaml`: `shapes`, `shapes-seq`, `regression`.
- `config/model/*.yaml`: `diffusion`, `tfnet`, `dilresnet`.
- `config/*_experiment.yaml`: experiment presets and sweeps.
- `config/hydra/launcher/slurm.yaml`: SLURM launcher settings.

Custom OmegaConf resolvers are registered in `train.py`:

- `${if_eq:a,b,then,otherwise}`: conditional interpolation.
- `${eval:"..."}`: evaluate a Python expression with `math` in scope.

> **Note:** the example configs contain cluster-specific absolute paths
> (`/data1/...`, `/data3/...`). Override `data.root`, `samples_root`, and
> `model.mesh_ckpt_path` for your environment.

## Reproducibility

- Pass an explicit `seed` to training and evaluation scripts.
- Log the resolved config to W&B (`print_config`/`log_hyperparameters`); the
  config is also stored in checkpoints by `ConfigInCheckpoint`.
- Pin dependency versions (`pip freeze > requirements.lock` in your environment).
- Use the same OpenFOAM version (10) and data statistics (`stats.pickle`) across
  runs.
- Full bitwise determinism is not guaranteed; CUDA kernels and data loading may
  introduce small non-determinism.

## Development

```bash
pip install -e ".[dev]"

ruff check .
black --check .
isort --check-only .
# pytest   # uncomment once tests are added
```

Tests are not included yet; `pytest` is listed in the `dev` extra for the
intended test suite.

## Citation

If you use this code, please cite the corresponding paper. A BibTeX entry will be
added here once the publication is available.

## License

This project is released under the [MIT License](LICENSE).

The `diffusion_net/` directory is vendored from the
[diffusion-net](https://github.com/nmwsharp/diffusion-net) project and is also
MIT-licensed (© 2020–2021 Nicholas Sharp and coauthors). The `turbdiff/` package
headers credit © 2024 Marten Lienen and the Technical University of Munich.

## Acknowledgements

- Marten Lienen and the Technical University of Munich for the original
  `turbdiff` codebase.
- Nicholas Sharp and coauthors for `diffusion-net`.
- The OpenFOAM community for the LES solver and case templates.
