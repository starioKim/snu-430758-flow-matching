# How Much Optimal Transport Is Enough for Few-Step Flow Matching?

430.758 Generative Diffusion Models, Track D. This project replicates Lecture 11, Figure 2, and then tests the same three pairing rules in learned two-moons flows. The [four-page report](paper/report.pdf) includes the setup, results, and limitations. The [full experiment configuration](config.json) fixes all seeds and numerical settings.

## Run the project

Use Python 3.11 or newer. For GPU training install a CUDA build of PyTorch appropriate for the driver. The archived training used PyTorch 2.10.0+cu128 on an RTX A6000. The CPU path and all plotting commands use the same source.

```bash
python -m pip install -r requirements.txt
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

The repository includes the evaluation outputs for all 15 trained models. From the repository root, each command generates one figure without retraining.

| Report figure | Command |
| --- | --- |
| 1. Pairings | `python analyze.py --figure pairing` |
| 2. Euler evaluation curves | `python analyze.py --figure curves` |
| 3. Generated samples | `python analyze.py --figure samples` |
| 4. Matched-cost solver and trajectories | `python analyze.py --figure mechanism` |

Run `python analyze.py` to regenerate all four figures and `results/summary.json`, which contains tables, per-seed metrics, and the target-sample sensitivity checks.

To reproduce the runs in a fresh directory:

```bash
python benchmark.py --output reproduction
python train.py --device cuda --output reproduction
python analyze.py --results reproduction --figures reproduction/figures
```

Use `--device cpu` for CPU training. On a cluster with the `a6000` partition, the GPU training command can be replaced with `sbatch --wait train.slurm --output reproduction`. Submit from the repository root with Python and the dependencies on the job's path. `FLOW_PYTHON` can point to a specific interpreter.

`results/pairing.csv` stores the 500 paired point-cloud draws at each of three scales. The examples used for Figure 1 are archived as `pairing_*.npz`. Each `results/runs/` archive contains the shared-start outputs from each solver and reference trajectories. Its companion JSON contains the config hash, fit time, and training-loss samples. Evaluation starts, target samples, and projections are in `results/evaluation.npz`. The recorded CPU and GPU environments are `results/benchmark_environment.json` and `results/training_environment.json`. Small floating-point differences can occur across devices and library builds.

## Build the report

```bash
cd paper
tectonic report.tex
```

The report uses the unmodified [NeurIPS 2026 style](https://neurips.cc/Conferences/2026/CallForPapers). The XeTeX build uses Times New Roman or TeX Gyre Termes. Edit the author line through `\ProjectAuthor` in `paper/report.tex`.
