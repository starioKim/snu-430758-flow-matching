# When Two Calls Beat Four in Flow Matching

Shingeon Kim · SNU 430.758 Generative Diffusion Models · Track D

[Four-page report](paper/overnight_report.pdf) · [Result and seed index](REPLAY.md#result-and-seed-index) · [Full replay](REPLAY.md)

Why do two half steps make the moons thicker than one full step? With the same network and starting noise, four velocity calls bring the endpoints much closer to a fine RK4 solution, yet increase width error by a factor of 7.5. The [sample comparison](paper/figures/course_moon_steps.pdf) shows the effect on one test set. The paper connects it to the optimal transport example in Lecture 11 and tests how much of the gain survives fine integration on Fashion-MNIST.

## CPU quick start

Run these commands from the repository root with Python 3.11 or newer. Both checkpoint archives are included. The quick start and all four figures run on CPU.

```bash
python -m pip install -r requirements.txt
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
inputs=$(mktemp -d)
tar -xzf results/overnight/moon_reference_inputs.tar.gz -C "$inputs"
python course_lecture_grid_bounds.py --output "$inputs/grid.json"
python -c 'import json,sys; assert json.load(open(sys.argv[1])) == json.load(open(sys.argv[2]))' "$inputs/grid.json" results/overnight/lecture_count_seed/grid_bounds.json
python check_report_cpu.py "$inputs"
```

The last command checks five models for one seed on one test set. Add `--full` to recompute the two-call and RK4 projection and width scores on all 99 thin-moon checkpoints and all 16 sets of test points. Use `--full --arm midpoint_projection` to check only that arm across all seeds. The comparison allows for rounding differences between CPU and GPU. [Additional CPU replays and training instructions](REPLAY.md)

## One command per figure

| Report figure | Command |
| --- | --- |
| 1. Same network at two and four calls and fine RK4 | `python plot_moon_steps.py` |
| 2. Lecture 11 reconstructed pairings | `python plot_lecture_recipe.py` |
| 3. Paired ring-width scores by seed | `python plot_course_results.py ring-seeds` |
| 4. Blending two fixed velocities | `python plot_course_results.py rollout-reference` |

Figure 1 runs the first archived midpoint model on CPU and prints each panel’s median distance to the nearest arc. All four commands write PDFs under `paper/figures/`.

## Build the report

The submitted PDF uses Tectonic 0.17.0 and Times New Roman. Install the font before regenerating the figures for an exact match. Otherwise Matplotlib uses a serif fallback.

```bash
(cd paper && SOURCE_DATE_EPOCH=1796237400 tectonic overnight_report.tex)
```
