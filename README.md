# Local Geometry in Few-Step Flow Matching

Shingeon Kim · SNU 430.758 Generative Diffusion Models · Track D

[Four-page report](paper/overnight_report.pdf) · [Result and seed index](REPLAY.md#result-and-seed-index) · [Full replay](REPLAY.md)

This project reconstructs Lecture 11 Figure 2 and asks why an endpoint-trained flow gives accurate widths with only two velocity evaluations. On thin moons, much of the gain comes from the coarse update. On held-out Fashion-MNIST images, part of the width gain persists under fine RK4 for both Euler- and midpoint-trained models.

## CPU quick start

Use Python 3.11 or newer. From the repository root:

```bash
python -m pip install -r requirements.txt
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
inputs=$(mktemp -d)
tar -xzf results/overnight/moon_reference_inputs.tar.gz -C "$inputs"
python course_lecture_grid_bounds.py --output "$inputs/grid.json"
python -c 'import json,sys; assert json.load(open(sys.argv[1])) == json.load(open(sys.argv[2]))' "$inputs/grid.json" results/overnight/lecture_count_seed/grid_bounds.json
python check_report_cpu.py "$inputs"
```

The quick checkpoint check covers one archived seed and one cloud. Add `--full` to recompute the two-call and RK4 projection and width scores on all 99 thin-moon checkpoints and all 16 audit clouds from the package. Add `--arm midpoint_projection` to isolate one full arm. The audit accepts small CPU/GPU numerical differences. [Additional CPU replays and training instructions](REPLAY.md)

## One command per figure

| Report figure | Command |
| --- | --- |
| 1. Lecture 11 reconstructed pairings | `python plot_lecture_recipe.py` |
| 2. Paired ring-width scores by seed | `python plot_course_results.py ring-seeds` |
| 3. Blending two fixed velocities | `python plot_course_results.py rollout-reference` |

Build the PDF with `cd paper && tectonic overnight_report.tex`. The submitted build used Tectonic 0.17.0 and Times New Roman, with `SOURCE_DATE_EPOCH=1796237400`.

Earlier reports and exploratory experiments are preserved in the [research archive](https://github.com/starioKim/snu-430758-flow-matching/tree/research-archive).
