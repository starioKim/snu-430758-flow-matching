# When Two Calls Beat Four in Flow Matching

Shingeon Kim · SNU 430.758 Generative Diffusion Models · Track D

[Figures](#one-command-per-figure) · [Results, settings and seeds](REPLAY.md#result-and-seed-index) · [CPU replay](REPLAY.md#recompute-the-numerical-results-on-cpu) · [Training](REPLAY.md#refit-on-cpu)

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

The last command checks five models for one seed on one test set. Add `--full` to recompute the two-call and RK4 projection and width scores on all 99 thin-moon checkpoints and all 16 test sets. Use `--full --arm midpoint_projection` to check only that arm across all seeds. The comparison allows for rounding differences between CPU and GPU.

## One command per figure

Each command creates its own PDF in `figures/` using the bundled inputs. Figure 1 also prints the median distances to the nearest arc. The plots use Times New Roman when available and a serif fallback otherwise.

| Report figure | Command | Output |
| --- | --- | --- |
| 1. Two calls, four calls and fine RK4 | `python plot_moon_steps.py` | `course_moon_steps.pdf` |
| 2. Lecture 11 pairings | `python plot_lecture_recipe.py` | `lecture_recipe.pdf` |
| 3. Ring width by seed | `python plot_course_results.py ring-seeds` | `course_ring_seeds.pdf` |
| 4. Blending two velocities | `python plot_course_results.py rollout-reference` | `course_moon_solver_weights.pdf` |
