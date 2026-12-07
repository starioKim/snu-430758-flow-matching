# Confirmation with 20 new fit seeds

Thin moons and the thin eight-mode ring use 20 new model seeds for each of the three coupling groups. Both use 16 new audit clouds of 2,048 points. The four fixed sampling settings were two-call Euler, four-call Euler, four-call midpoint and 512-call RK4. Bootstrapping pairs the same fit seeds and audit clouds across methods.

At four calls on thin moons, changing only the OT-16 integrator from Euler to midpoint changes SW2 by −.00439 [−.00680, −.00191] and normalized support error by +.534 [.446, .614]. Both errors rise on the thin ring. At 512 calls, the OT-16 minus OT-64 SW2 gap is .00062 [−.00006, .00137] on thin moons and .00580 [.00120, .01145] on the thin ring. The two-call Euler fractions of the full OT-64 gain recovered by OT-16 are 92.35% and 94.29%, respectively. The [train-only support audit](https://github.com/starioKim/snu-430758-flow-matching/tree/research-archive/results/overnight/surrogate_support) repeats the local comparison with a support estimated from separate training points.

Run from the repository root after regenerating the discovery fit and sampler archives documented in the main README.

```bash
seeds=(431 449 467 487 503 521 541 557 577 593 613 631 647 661 677 691 709 727 743 761)
python overnight_evaluation.py prepare --root overnight/fresh20 --seed 923017 --audit-clouds 16 --model-seeds "${seeds[@]}"
for regime in moons_002 ring8_002; do
  python overnight_teachers.py --device cpu --output reproduction/overnight/fresh20_teachers --regime "$regime" --seeds "${seeds[@]}"
  python overnight_baselines.py --device cpu --teachers reproduction/overnight/fresh20_teachers --regimes "$regime" --groups 1 16 64 --data overnight/fresh20/data --output overnight/fresh20/methods --seeds "${seeds[@]}" --settings euler_2 euler_4 midpoint_4 rk4_512 --timing-repetitions 0
done
python coupling_solver_audit.py --confirm overnight/fresh20 --regimes moons_002 ring8_002 --output overnight/fresh20/coupling.json
python overnight_fixed.py --root overnight/fresh20 --regimes moons_002 ring8_002 --output overnight/fresh20/fixed_solver.json
```

For a confirmation-only replay, regenerate the discovery index with `python overnight_evaluation.py prepare --root overnight` and keep the published discovery scores by adding `--reuse-discovery results/overnight/fresh20/coupling.json` to the coupling audit command.

The [cold CPU replay](cold_replay.json) used a clean extraction and regenerated all 120 model files and 480 solver archives byte for byte. It also reproduced the paired fresh scores and the trajectory report.

[Fixed solver contrast](fixed_solver.json) · [Coupling comparisons and all paired score matrices](coupling.json)
