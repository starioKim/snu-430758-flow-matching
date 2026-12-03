"""Test adding training-only patch occupancy to the thin-moon width loss."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs, target_sampler
from synthetic_endpoint_bridge import file_digest, frozen_json
from synthetic_width_repair import CALIBRATION_POINTS, REGIME, SOLVERS, SURROGATE_ROOT, WidthProfile, cloud_pack, fit_arm, score
from train import Velocity, solve


DEV_SEEDS = (1709, 1721, 1723)
AUDIT_SEEDS = (1741, 1747, 1753, 1759, 1777, 1783, 1787, 1789)
DESIGNS = {
    "validation": {"seed": 2083613, "clouds": 6, "points": 1_024},
    "audit": {"seed": 2083621, "clouds": 12, "points": 2_048},
}
CALIBRATION_SEED = 2083633
BOOTSTRAP_SEED = 2083641
DRAWS = 10_000
STRENGTHS = (0., .02, .08, .32)
ALLOWANCE = .05


class MassProfile(WidthProfile):
    def __init__(self, config, width_strength, mass_strength):
        super().__init__(config)
        fit = read_config(SURROGATE_ROOT / "fit_lock.json")["regimes"][REGIME]
        cells = fit["by_k"][str(fit["selected_k"])]["cells"]
        lengths = [cell["points"] for cell in cells]
        self.centers = torch.stack([nodes.mean(0) for nodes in self.nodes.split(lengths)])
        separation = cdist(self.centers.numpy(), self.centers.numpy())
        np.fill_diagonal(separation, np.inf)
        self.temperature = float(0.6 * np.median(separation.min(axis=1)))
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Patch centers must have a positive separation.")

        settings = config["experiment"]
        points = target_sampler(settings["target_kind"])(np.random.default_rng(CALIBRATION_SEED),
                                                        CALIBRATION_POINTS, settings["data_noise"])
        self.reference_mass = self.cloud_mass(torch.as_tensor(points[None], dtype=torch.float32))[0]
        self.mass_multiplier = mass_strength / width_strength
        # Keep the baseline separate in the experiment receipt even though the additional term is zero.
        self.receipt["soft_mass"] = {
            "centers": int(len(self.centers)),
            "temperature": self.temperature,
            "reference_seed": CALIBRATION_SEED,
            "reference_points": CALIBRATION_POINTS,
            "mass_strength": mass_strength,
        }

    def cloud_mass(self, points):
        distance_sq = (points[..., None, :] - self.centers).square().sum(dim=-1)
        membership = (-distance_sq / (2 * self.temperature**2)).softmax(dim=-1)
        return membership.mean(dim=-2)

    def loss(self, generated, truth):
        width = super().loss(generated, truth)
        if self.mass_multiplier == 0:
            return width
        mass = self.cloud_mass(generated[None])[0]
        return width + self.mass_multiplier * (mass - self.reference_mass).abs().sum() / 2


@torch.inference_mode()
def soft_mass_tv(work, fits, pack, profile, settings, solvers):
    rows = {label: [] for label in solvers}
    for item in fits:
        field = Velocity(settings["width"], settings["depth"]).eval()
        checkpoint = work / item["checkpoint"]
        if file_digest(checkpoint) != item["checkpoint_sha256"]:
            raise ValueError(f"Unexpected checkpoint for patch-mass scoring: {checkpoint}")
        field.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        for label, (method, steps) in solvers.items():
            points = solve(field, pack["starts"], method, steps).reshape(pack["shape"])
            generated_mass = profile.cloud_mass(torch.from_numpy(points))
            rows[label].append((generated_mass - pack["target_mass"]).abs().sum(dim=1).numpy() / 2)
    return {label: np.stack(values) for label, values in rows.items()}


def make_pack(work, profile, settings, split):
    pack, digest = cloud_pack(work, profile, settings, split, design=DESIGNS[split])
    with np.load(work / "clouds" / f"{split}.npz") as archive:
        target = torch.as_tensor(archive["target"], dtype=torch.float32)
        pack["target_mass"] = profile.cloud_mass(target)
    return pack, digest


def score_all(work, fits, pack, profile, settings, solvers):
    scores = score(work, fits, pack, profile, settings, solvers)
    for label, values in soft_mass_tv(work, fits, pack, profile, settings, solvers).items():
        scores[label]["soft_patch_mass_tv"] = values
    return scores


def train_set(work, stage, name, config, profile, seeds, updates, width_strength):
    return [fit_arm(work, stage, name, config, profile, seed, updates, "global", width_strength)
            for seed in seeds]


def select_strength(work, config, profiles, width_strength):
    settings = config["experiment"]
    pack, digest = make_pack(work, profiles[0.], settings, "validation")
    means = {}
    for s, profile in profiles.items():
        fits = train_set(work, "development", f"mass_{s:g}", config, profile, DEV_SEEDS,
                         settings["updates"], width_strength)
        scores = score_all(work, fits, pack, profile, settings, {"midpoint_2": SOLVERS["midpoint_2"]})
        means[s] = {metric: float(rows.mean()) for metric, rows in scores["midpoint_2"].items()}
    # Width and SW2 are evaluated using training-only geometry in this selection phase.
    caps = {metric: means[0.][metric] * (1 + ALLOWANCE) for metric in ("sw2", "surrogate_width_w1")}
    eligible = [s for s, metrics in means.items() if all(metrics[m] <= cap for m, cap in caps.items())]
    choice = min(eligible, key=lambda s: (means[s]["soft_patch_mass_tv"], s))
    lock = {"strength": choice, "caps": caps, "eligible": eligible, "validation_pack_sha256": digest,
            "validation_means": {str(s): row for s, row in means.items()}}
    lock_path = work / "strength_lock.json"
    if lock_path.exists():
        previous = read_config(lock_path)
        if previous["validation_pack_sha256"] != digest or previous["strength"] != choice:
            raise ValueError("The selection no longer agrees with the frozen strength and validation inputs.")
        lock = previous
    else:
        write_json(lock_path, lock)
    print(f"Locked patch-mass strength {choice:g}.", flush=True)
    return lock


def test(work, config, profiles, width_strength, choice, published_updates):
    settings = config["experiment"]
    updates = settings["updates"]
    width = train_set(work, "audit", "width", config, profiles[0.], AUDIT_SEEDS, updates, width_strength)
    balance = (train_set(work, "audit", "balanced", config, profiles[choice], AUDIT_SEEDS, updates, width_strength)
               if choice else width)
    timings = {name: float(np.mean([item["fit_seconds"] for item in fits]))
               for name, fits in (("width", width), ("balanced", balance))}
    longer = round(updates * timings["balanced"] / timings["width"] / 100) * 100 if choice else updates
    if published_updates is not None:
        longer = published_updates
    timing_lock = {"short_fit_means": timings, "longer_width_updates": longer}
    frozen_json(work / "timing_lock.json", timing_lock)
    if longer == updates:
        width_budget = width
    else:
        width_budget = train_set(work, "audit", "longer_width", config, profiles[0.], AUDIT_SEEDS,
                                 longer, width_strength)
    fits = {"width": width, "balanced": balance, "longer_width": width_budget}
    pack, digest = make_pack(work, profiles[0.], settings, "audit")
    paired = {name: score_all(work, records, pack, profiles[0.], settings, SOLVERS) for name, records in fits.items()}
    weights = bootstrap_weights(len(AUDIT_SEEDS), DESIGNS["audit"]["clouds"], DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    return {
        "test_pack_sha256": digest,
        "timing_lock": timing_lock,
        "measured_fit_seconds": {name: float(np.mean([r["fit_seconds"] for r in records]))
                                 for name, records in fits.items()},
        "fits": fits,
        "mean_scores": {name: {s: {m: summarize(v, weights) for m, v in values.items()} for s, values in data.items()}
                        for name, data in paired.items()},
        "balanced_minus_width": {
            name: {s: {m: summarize(v - paired[name][s][m], weights) for m, v in values.items()}
                   for s, values in paired["balanced"].items()}
            for name in ("width", "longer_width")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width-receipt", type=Path, default=ROOT / "results/overnight/synthetic_width_repair.json")
    parser.add_argument("--work", type=Path, default=ROOT / "reproduction/overnight/synthetic_mass_balance")
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/synthetic_mass_balance.json")
    parser.add_argument("--budget-receipt", type=Path, help="Replay the published longer width-only budget.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    receipt = read_config(args.width_receipt)
    width_strength = receipt["strength_lock"]["selected_strength"]
    if width_strength <= 0 or receipt["protocol"]["regime"] != REGIME:
        raise ValueError("The prior width intervention must provide a positive frozen moon strength.")
    profiles = {s: MassProfile(config, width_strength, s) for s in STRENGTHS}
    design = {
        "development_seeds": list(DEV_SEEDS), "audit_seeds": list(AUDIT_SEEDS),
        "clouds": DESIGNS, "mass_strengths": list(STRENGTHS), "width_strength": width_strength,
        "width_receipt_sha256": file_digest(args.width_receipt),
        "primary": "Same-update balanced minus width-only at two-call midpoint, using angular TV against held-out moons.",
        "selection": "Minimize validation TV over soft training-patch memberships subject to no more than 5% increases "
                     "in the frozen width-only validation SW2 and surrogate W1. Evaluate true support only in audit.",
        "mass_reference": profiles[0.].receipt["soft_mass"],
        "bootstrap_draws": DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
    }
    frozen_json(args.work / "protocol.json", design)
    lock = select_strength(args.work, config, profiles, width_strength)
    published_updates = None
    if args.budget_receipt is not None:
        published = read_config(args.budget_receipt)
        if (published["protocol"] != design
                or published["selection"]["strength"] != lock["strength"]):
            raise ValueError("The replay must preserve the published study and validation selection.")
        published_updates = published["audit"]["timing_lock"]["longer_width_updates"]
        if published_updates <= 0:
            raise ValueError("The published longer width-only update count must be positive.")
    write_json(args.out, {"protocol": design, "selection": lock,
                          "audit": test(args.work, config, profiles, width_strength, lock["strength"], published_updates)})


if __name__ == "__main__":
    main()
