# When Does Larger-Batch Optimal Transport Pay Off in Few-Step Flow Matching?

430.758 Generative Diffusion Models, Track D. This project reproduces Lecture 11, Figure 2, then tests whether solver choice changes the benefit of a larger OT pairing group. The study includes the original two-moons run and four additional targets (two shapes at two noise widths). The [four-page report](paper/report.pdf) uses separate sets for choosing a solver and auditing the choice.

## Run the project

Use Python 3.11 or newer. For GPU training install a CUDA build of PyTorch appropriate for the driver. The archived training used PyTorch 2.10.0+cu128 on an RTX A6000. The CPU path and all plotting commands use the same source.

```bash
python -m pip install -r requirements.txt
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

The repository includes the original 15 EMA checkpoints and evaluation outputs for all 75 fits. [config.json](config.json) fixes the architecture, seeds, and solver budgets. [regimes_config.json](regimes_config.json) defines the four extended conditions. From the repository root, each command generates one report figure without retraining.

| Report figure | Command |
| --- | --- |
| 1. Pairings | `python analyze.py --figure pairing` |
| 2. Held-out solver decision map | `python plot_regimes.py --figure decisions` |
| 3. OT-16 versus OT-64 at fixed evaluation counts | `python plot_regimes.py --figure contrasts` |
| 4. Distance from the target support | `python plot_regimes.py --figure fidelity` |

Run `python plot_regimes.py --figure samples` for the supplementary held-out sample gallery. `python analyze_regimes.py` recomputes the decision map inputs and the full per-seed metrics in `results/regimes_summary.json`. `python benchmark_regimes.py` recomputes the finite-cloud results in `results/regime_pairing.json`.

## Repeat the four-regime experiment

From the repository root:

```bash
sbatch --wait regimes.slurm --output reproduction/regimes
python analyze_regimes.py --regimes reproduction/regimes --output reproduction/regimes_summary.json
python plot_regimes.py --results reproduction/regimes --summary reproduction/regimes_summary.json --figures reproduction/figures
```

The Slurm job uses one A6000 and trains all 60 models sequentially. For a local run, replace the first command with `python train_regimes.py --device cuda --output reproduction/regimes`, or choose `--device cpu`. Each regime writes a resolved config, separate selection and audit clouds, and sampled outputs for every solver budget under `runs/`. The audit freezes settings selected on the selection cloud. The reported timings for these regimes are estimates using the original A6000 timing profile pooled by solver and number of evaluations, with the same architecture and inference batch size.

## Repeat the original two-moons experiment

The extended results use the original timing profile in `results/latency.json`. Its provenance and the initial sample-quality evaluation can be reproduced separately:

```bash
python benchmark.py --output reproduction
python train.py --device cuda --output reproduction
python analyze.py --results reproduction --figures reproduction/figures
```

Use `--device cpu` for CPU training. On a cluster with the `a6000` partition, the GPU training command can be replaced with `sbatch --wait train.slurm --output reproduction`. Submit from the repository root with Python and the dependencies on the job's path. `FLOW_PYTHON` can point to a specific interpreter.

To repeat both training and latency measurements on the same GPU:

```bash
sbatch --wait latency.slurm reproduction/timed
python benchmark.py --output reproduction/timed
python analyze.py --results reproduction/timed --figures reproduction/timed/figures
python analyze_timing.py --results reproduction/timed --figure reproduction/timed/figures/latency.pdf
```

Latency measures serial, synchronized wall time with inputs and outputs on the GPU. Each timing condition has five randomized blocks of 12 requests. Raw timing and per-seed fit costs are in `results/latency.json`. Retraining for timing produced the same evaluation arrays as the original run. `python analyze.py` and `python analyze_timing.py` regenerate the original figures and summary values.

`results/pairing.csv` stores the 500 paired point-cloud draws at each of three scales. The examples used for Figure 1 are archived as `pairing_*.npz`. Each `results/runs/` archive contains the shared-start outputs from each solver and reference trajectories. Its companion JSON contains the config hash, fit time, and training-loss samples. Evaluation starts, target samples, and projections are in `results/evaluation.npz`. The recorded CPU and GPU environments are `results/benchmark_environment.json` and `results/training_environment.json`. Small floating-point differences can occur across devices and library builds.

## Build the report

```bash
cd paper
tectonic report.tex
```

The report uses the unmodified [NeurIPS 2026 style](https://neurips.cc/Conferences/2026/CallForPapers). The XeTeX build uses Times New Roman or TeX Gyre Termes. Edit the author line through `\ProjectAuthor` in `paper/report.tex`.
