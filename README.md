# How Much Optimal Transport Is Enough for Few-Step Flow Matching?

430.758 Generative Diffusion Models, Track D. This project replicates Lecture 11, Figure 2, and then tests the same three pairing rules in learned two-moons flows. The [four-page report](paper/report.pdf) includes the setup, results, and limitations. The [full experiment configuration](config.json) fixes all seeds and numerical settings.

## Run the project

Use Python 3.11 or newer. For GPU training install a CUDA build of PyTorch appropriate for the driver. The archived training used PyTorch 2.10.0+cu128 on an RTX A6000. The CPU path and all plotting commands use the same source.

```bash
python -m pip install -r requirements.txt
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

The repository includes the EMA weights and evaluation outputs for all 15 trained models. From the repository root, each command generates one report figure without retraining.

| Report figure | Command |
| --- | --- |
| 1. Pairings | `python analyze.py --figure pairing` |
| 2. Matched-quality inference latency | `python analyze_timing.py` |
| 3. Euler evaluation curves | `python analyze.py --figure curves` |
| 4. Generated samples | `python analyze.py --figure samples` |

Run `python analyze.py` to regenerate Figures 1, 3, and 4, the supplementary trajectory/solver figure, and `results/summary.json`. Run `python analyze_timing.py` to regenerate Figure 2 and `results/latency_summary.json`.

To reproduce the runs in a fresh directory:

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

Latency measures serial, synchronized wall time with inputs and outputs on the GPU. Each condition has five randomized blocks of 12 requests; analysis averages the per-seed median block times. Quality eligibility is determined by mean SW₂ over the five seeds. Break-even counts use end-to-end fit time, excluding evaluation and serialization, and are conditional on the hardware, batch size, quality set, and solver set. The archived raw timing and per-seed fit costs are in `results/latency.json`. Retraining for timing produced exactly the same evaluation arrays as the original run.

`results/pairing.csv` stores the 500 paired point-cloud draws at each of three scales. The examples used for Figure 1 are archived as `pairing_*.npz`. Each `results/runs/` archive contains the shared-start outputs from each solver and reference trajectories. Its companion JSON contains the config hash, fit time, and training-loss samples. Evaluation starts, target samples, and projections are in `results/evaluation.npz`. The recorded CPU and GPU environments are `results/benchmark_environment.json` and `results/training_environment.json`. Small floating-point differences can occur across devices and library builds.

## Build the report

```bash
cd paper
tectonic report.tex
```

The report uses the unmodified [NeurIPS 2026 style](https://neurips.cc/Conferences/2026/CallForPapers). The XeTeX build uses Times New Roman or TeX Gyre Termes. Edit the author line through `\ProjectAuthor` in `paper/report.tex`.
