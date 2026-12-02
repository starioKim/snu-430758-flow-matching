"""Analytic sensitivity of Gaussian RBF-MMD to errors in a thin normal coordinate."""

import argparse
import hashlib
import math
from pathlib import Path

import matplotlib
import numpy as np

from flow import ROOT, read_config, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REQUIRED_DIMENSIONS = (2, 16, 64)
DIMENSION_PANEL = (2, 4, 8, 16, 32, 64, 128)
NORMAL = 1


def population_variances(dimensions, sigma, nuisance_rms, nuisance_mode="trace"):
    nuisance_dimensions = dimensions - 2
    if nuisance_mode == "trace":
        per_coordinate = nuisance_rms**2 / max(nuisance_dimensions, 1)
    else:
        # Match the trace-fixed distribution at D=16. Hold its *coordinate*
        # variance fixed as D increases, to distinguish total noise from D.
        per_coordinate = nuisance_rms**2 / (16 - 2)
    return np.array([1.0, sigma**2, *([per_coordinate] * nuisance_dimensions)])


def gaussian_kernel_expectation(left_cov, right_cov, bandwidth, transform=None):
    covariance = left_cov + right_cov
    if transform is not None:
        covariance = transform @ covariance @ transform.T
    sign, logdet = np.linalg.slogdet(np.eye(len(covariance)) + covariance / bandwidth**2)
    if sign <= 0:
        raise ValueError("The Gaussian kernel expectation requires a positive determinant.")
    return math.exp(-0.5 * logdet)


def centered_difference(unit_offset):
    """Stable evaluation of (1-u)^(-1/2)+(1+u)^(-1/2)-2."""
    a, b = math.sqrt(1 - unit_offset), math.sqrt(1 + unit_offset)
    product = a * b
    # Rationalize both 1-ab and a+b-2. The direct difference loses the
    # sigma^4 contribution to floating-point cancellation for thin widths.
    return (2 * unit_offset**2 / (1 + product)) * (1 - 1 / (a + b + 2)) / product


def mmd2(variances, width_multiple, bandwidth, transform=None):
    """Use the determinant lemma for a variance change along one coordinate."""
    sigma2 = variances[NORMAL]
    defect = (width_multiple**2 - 1) * sigma2 / bandwidth**2
    if transform is None:
        baseline = 1 + 2 * variances / bandwidth**2
        log_kxx = -0.5 * np.log(baseline).sum()
        eta = defect / baseline[NORMAL]
    else:
        covariance = (transform * variances) @ transform.T
        baseline = np.eye(len(covariance)) + 2 * covariance / bandwidth**2
        log_kxx = -0.5 * np.linalg.slogdet(baseline)[1]
        direction = transform[:, NORMAL]
        eta = defect * (direction @ np.linalg.solve(baseline, direction))
    middle = 1 + eta
    return math.exp(log_kxx) * centered_difference(eta / middle) / math.sqrt(middle)


def whiten(variances, standardized_train_covariance):
    standard = np.sqrt(variances)
    covariance = (standardized_train_covariance * standard) * standard[:, None]
    spectrum, directions = np.linalg.eigh(covariance)
    if min(spectrum) <= 0:
        raise ValueError("The train covariance must be positive definite for full whitening.")
    transform = directions.T / np.sqrt(spectrum)[:, None]
    # Make the rule explicit even though this trace is D in exact arithmetic.
    trace_bandwidth = math.sqrt(float(np.trace(transform @ covariance @ transform.T)))
    return transform, trace_bandwidth, directions[:, -2:].T


def train_covariance(dimensions, seed, count):
    generator = np.random.default_rng(np.random.SeedSequence([seed, dimensions, 1]))
    samples = generator.standard_normal((count, dimensions))
    return np.cov(samples, rowvar=False)


def monte_carlo(dimensions, sigma, multiple, bandwidth, nuisance, seed, count):
    """Antithetic common draws remove the leading signed cancellation noise."""
    generator = np.random.default_rng(np.random.SeedSequence([seed, dimensions, 2]))
    variances = population_variances(dimensions, sigma, nuisance)
    widths = np.sqrt(variances)
    copies = []
    for start in range(0, count, 4096):
        block = min(4096, count - start)
        left = generator.standard_normal((block, dimensions)) * widths
        right = generator.standard_normal((block, dimensions)) * widths
        diff = left - right
        unaffected_sq = np.sum(diff[:, np.arange(dimensions) != NORMAL] ** 2, axis=1)
        common = np.exp(-unaffected_sq / (2 * bandwidth**2))
        x, y = left[:, NORMAL], right[:, NORMAL]

        def score(b):
            inside = np.stack((x - b, multiple * (x - b), x - multiple * b, multiple * x - b))
            xx, yy, xy, yx = np.exp(-inside**2 / (2 * bandwidth**2))
            return xx + yy - xy - yx

        copies.append(common * (score(y) + score(-y)) / 2)
    estimates = np.concatenate(copies)
    mean = float(estimates.mean())
    error = float(estimates.std(ddof=1) / math.sqrt(count))
    exact = mmd2(variances, multiple, bandwidth)
    discrepancy = (mean - exact) / error
    return {"dimensions": dimensions, "sigma": sigma, "mmd2_estimate": mean, "standard_error": error,
            "mmd2_exact": exact, "z_discrepancy": discrepancy,
            "within_six_standard_errors": bool(abs(discrepancy) <= 6)}


def records_for(dimensions, sigma, args, covariance):
    variances = population_variances(dimensions, sigma, args.nuisance_rms)
    transform, trace_h, _ = whiten(variances, covariance)
    fixed_coordinate = population_variances(dimensions, sigma, args.nuisance_rms, "coordinate")
    return {
        "ambient_fixed_trace": math.sqrt(mmd2(variances, args.width_multiple, args.bandwidth)),
        "ambient_fixed_coordinate_variance": math.sqrt(mmd2(fixed_coordinate, args.width_multiple, args.bandwidth)),
        "train_whitened_fixed_bandwidth": math.sqrt(mmd2(variances, args.width_multiple, 1.0, transform)),
        "train_whitened_trace_bandwidth": math.sqrt(mmd2(variances, args.width_multiple, trace_h, transform)),
        "whitened_trace_bandwidth": trace_h,
        "orthogonal_rms_fixed_trace": float(math.sqrt(sum(variances[2:]))),
        "orthogonal_rms_fixed_coordinate_variance": float(math.sqrt(sum(fixed_coordinate[2:]))),
        "intrinsic_support_distance_w1_over_sigma": abs(args.width_multiple - 1) * math.sqrt(2 / math.pi),
    }


def practical_bands(args, covariances):
    if not args.pilot.is_file():
        return None
    archived = read_config(args.pilot)
    scenarios = {}
    for dim in REQUIRED_DIMENSIONS[1:]:
        variances = population_variances(dim, args.sigma, args.nuisance_rms)
        _, _, pca = whiten(variances, covariances[dim])
        bands = archived["dimensions"][str(dim)]["training_bandwidths"]
        intrinsic_projection = np.eye(dim)[:2]

        def average_kernel(bandwidths, transform=None):
            return math.sqrt(np.mean([
                mmd2(variances, args.width_multiple, width, transform) for width in bandwidths
            ]))

        scenarios[str(dim)] = {
            "bandwidths_from_ambient_pilot": bands,
            "raw_mmd_root": average_kernel(bands["ambient"]),
            "intrinsic_projection_same_raw_bandwidth_mmd_root": average_kernel(
                bands["ambient"], intrinsic_projection),
            "intrinsic_projection_pilot_projected_bandwidth_mmd_root": average_kernel(
                bands["projected"], intrinsic_projection),
            "train_rank2_pca_pilot_projected_bandwidth_mmd_root": average_kernel(bands["projected"], pca),
            "train_rank2_pca_thin_axis_retention": float(np.sum(pca[:, NORMAL] ** 2)),
        }
    return {
        "pilot_file_sha256": hashlib.sha256(args.pilot.read_bytes()).hexdigest(),
        "rule": "Square root of mean MMD squared across the pilot's three per-space bandwidths.",
        "scope": "These bandwidths are transferred to an analytic flat Gaussian. This does not measure an optimizer.",
        "by_dimension": scenarios,
    }


def plot(result, output):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(10.2, 3.1))
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.19, top=0.83, wspace=0.45)
    sigmas = result["sigma_grid"]
    palette = {2: "#536173", 16: "#16607c", 64: "#a3442a"}
    for name, records in result["width_sweep"].items():
        key = int(name)
        left.loglog(sigmas, [row["ambient_fixed_trace"] for row in records], color=palette[key],
                    label=f"Ambient {key}D", lw=1.2, linestyle={2: ":", 16: "-", 64: "--"}[key])
    records = result["width_sweep"]["64"]
    left.loglog(sigmas, [row["train_whitened_trace_bandwidth"] for row in records], color="#16806b",
                label="64D whitened, trace rule", lw=1.2)
    left.axhline(records[0]["intrinsic_support_distance_w1_over_sigma"],
                 color="#252a31", lw=0.9, linestyle="--", label="Intrinsic support W₁ / σ")
    left.set(title="(a) Shrinking the target width", xlabel="Target normal standard deviation σ",
             ylabel="Population discrepancy")
    left.legend(loc="lower right", fontsize=7, frameon=False)
    rows = result["dimension_sweep"]
    for axis, title, styles in (
        (middle, "(b) Ambient distances and nuisance", (
            ("ambient_fixed_trace", "Fixed total nuisance variance", "#285d7a", "o", "-"),
            ("ambient_fixed_coordinate_variance", "Fixed nuisance variance per axis", "#ab5637", "x", "--"),
        )),
        (right, "(c) Bandwidth after train whitening", (
            ("train_whitened_trace_bandwidth", "Trace bandwidth rule", "#16806b", "s", "-"),
            ("train_whitened_fixed_bandwidth", "Fixed bandwidth 1", "#6d5987", "d", ":"),
        )),
    ):
        for key, name, color, marker, style in styles:
            axis.semilogy(list(map(int, rows)), [row[key] for row in rows.values()],
                          label=name, color=color, marker=marker, ms=4, lw=1.2, linestyle=style)
        axis.set(title=title, xlabel="Ambient dimension", ylabel="Population RBF-MMD (root)")
        axis.set_xscale("log", base=2)
        axis.set_xticks(REQUIRED_DIMENSIONS, [str(dim) for dim in REQUIRED_DIMENSIONS])
        axis.legend(loc="lower left", fontsize=7, frameon=False)
    for axis in (left, middle, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", which="major", lw=0.45, alpha=0.4)
    fig.suptitle("A fixed-bandwidth RBF kernel can miss relative width error",
                 y=0.97, fontweight="bold", fontsize=11)
    sigma = result["settings"]["sigma"]
    fig.text(0.5, 0.039, f"Panels (b) and (c) fix σ = {sigma:g}. At 2D nuisance is absent. The whitening trace rule uses h² = trace of train-whitened covariance.",
             ha="center", fontsize=7)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def run(args):
    sigma_grid = np.geomspace(0.001, 0.2, 45).tolist()
    covariances = {dim: train_covariance(dim, args.seed, args.train_count) for dim in DIMENSION_PANEL}
    widths = {
        str(dim): [records_for(dim, sigma, args, covariances[dim]) for sigma in sigma_grid]
        for dim in REQUIRED_DIMENSIONS
    }
    dimensions = {str(dim): records_for(dim, args.sigma, args, covariances[dim]) for dim in DIMENSION_PANEL}
    smoke = [monte_carlo(dim, sigma, args.width_multiple, args.bandwidth, args.nuisance_rms,
                        args.seed, args.mc_draws) for dim in REQUIRED_DIMENSIONS for sigma in (0.008, 0.08)]
    if not all(row["within_six_standard_errors"] for row in smoke):
        raise RuntimeError("Seeded antithetic Monte Carlo smoke disagrees with the exact Gaussian calculation.")
    slopes = {
        dim: float(np.polyfit(np.log(sigma_grid[:8]),
                              np.log([row["ambient_fixed_trace"] for row in values[:8]]), 1)[0])
        for dim, values in widths.items()
    }
    result = {
        "settings": {key: getattr(args, key) for key in (
            "sigma", "width_multiple", "bandwidth", "nuisance_rms", "seed", "train_count", "mc_draws")},
        "theory": {
            "kernel": "k_h(x,y) = exp(-||x-y||²/(2h²)). For centered diagonal Gaussians, E k_h(X,Y) = product_j(1+(a_j+b_j)/h²)^(-1/2), where a_j,b_j are coordinate variances. Their difference is independently Gaussian by coordinate.",
            "one_width": "Only the normal variance changes from sigma² to lambda² sigma². Write r=sigma²/h², q=lambda², and A=product over unaffected coordinates of (1+2v_j/h²)^(-1/2). MMD²=A[(1+2r)^(-1/2)+(1+2qr)^(-1/2)-2(1+(1+q)r)^(-1/2)].",
            "expansion": "The constant and linear Taylor terms cancel. The coefficient of r² is (3/4)A(q-1)², so MMD=(sqrt(3)/2)sqrt(A)|q-1| sigma²/h²+O(sigma⁴/h⁴) for fixed h, fixed unaffected variances, and lambda not equal to 1.",
            "intrinsic_geometry": "Projected onto the intrinsic plane, distances to the noiseless line divided by sigma are |Z| and lambda|Z|. Their monotone coupling gives W1=|lambda-1|sqrt(2/pi), independent of sigma. The measurement excludes orthogonal nuisance and is not a full-space distance.",
            "dimension": "For m nuisance coordinates sharing fixed total variance tau² their factor in MMD squared is (1+2tau²/(mh²))^(-m/2), tending to exp(-tau²/h²). Under fixed coordinate variance v it is (1+2v/h²)^(-m/2), which decays exponentially as total nuisance energy increases. In 2D there are no nuisance coordinates.",
            "whitening": "Use a full linear whitener from independently drawn training moments only. Compare bandwidth h=1 to h=sqrt(trace of whitened training covariance). At population whitening, the latter is sqrt(D). The normal width remains visible for fixed D, but with this rule its relative contribution shrinks as D increases. A fixed whitened bandwidth can instead damp signals exponentially because whitening assigns unit variance to every nuisance coordinate.",
            "multiscale": "For a uniform mixture of fixed RBF bands the squared discrepancy is the mean of their squared discrepancies, so the root has the same order as sigma shrinks.",
            "claim_limit": "An analytic sensitivity control at fixed bandwidth, not an identification of why a fitted model's optimization converged or failed.",
        },
        "sigma_grid": sigma_grid,
        "width_sweep": widths,
        "small_sigma_fitted_log_log_slopes": slopes,
        "dimension_sweep": dimensions,
        "ambient_pilot_bandwidth_control": practical_bands(args, covariances),
        "seeded_antithetic_monte_carlo": smoke,
    }
    write_json(args.output / "sensitivity.json", result)
    plot(result, args.output / "sensitivity.pdf")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "overnight" / "mmd_width_sensitivity")
    parser.add_argument("--pilot", type=Path, default=ROOT / "results" / "overnight" / "ambient" / "pilot.json")
    parser.add_argument("--sigma", type=float, default=0.02)
    parser.add_argument("--width-multiple", type=float, default=2.0)
    parser.add_argument("--bandwidth", type=float, default=0.25)
    parser.add_argument("--nuisance-rms", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=514907)
    parser.add_argument("--train-count", type=int, default=4096)
    parser.add_argument("--mc-draws", type=int, default=32768)
    args = parser.parse_args()
    if (min(args.sigma, args.width_multiple, args.bandwidth, args.nuisance_rms) <= 0
            or args.width_multiple == 1 or args.seed < 0 or args.train_count <= max(DIMENSION_PANEL)
            or args.mc_draws < 512):
        parser.error("Use positive widths, a non-unit multiplier, and sufficient training/Monte Carlo points.")
    result = run(args)
    for dim in REQUIRED_DIMENSIONS:
        row = result["dimension_sweep"][str(dim)]
        print(f"{dim}D: MMD {row['ambient_fixed_trace']:.5g} ambient, "
              f"{row['train_whitened_trace_bandwidth']:.5g} whitened; "
              f"local W1/sigma {row['intrinsic_support_distance_w1_over_sigma']:.5g}")


if __name__ == "__main__":
    main()
