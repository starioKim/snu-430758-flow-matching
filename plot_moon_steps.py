"""Plot one fixed set of thin-moon samples at three integration budgets."""

from hashlib import sha256
from io import BytesIO
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from course_moon_flow_reference import CURVE, REFERENCE, SUBJECT, endpoint
from flow import ROOT, read_config
from plot_course_results import BLUE, ORANGE, RESULTS, configure_report_fonts, save
from regimes import regime_configs, target_distance
from train import Velocity


def read_member(archive, name, digest):
    data = archive.extractfile(name).read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    return BytesIO(data)


@torch.inference_mode()
def moon_samples(report):
    protocol = report["protocol"]
    settings = dict(regime_configs(ROOT / "regimes_config.json"))[protocol["regime"]]["experiment"]
    seed = protocol["fit_seed_shards"][0][0]
    record = protocol["source_checkpoints"]["midpoint_width"][str(seed)]
    with tarfile.open(RESULTS / "moon_reference_inputs.tar.gz") as archive:
        audit = read_member(archive, "factorial/clouds/audit.npz", protocol["audit_sha256"])
        weights = read_member(archive, "factorial/" + record["path"], record["sha256"])
    with np.load(audit, allow_pickle=False) as clouds:
        starts = torch.from_numpy(clouds["source"][0])
        real = clouds["target"][0]

    model = Velocity(settings["width"], settings["depth"]).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    scores = report["scores"]["midpoint_width"]
    sigma = settings["data_noise"]
    real_distances = np.sort(target_distance(real, "moons"))
    print(f"Median distance to the nearest arc in noise units (seed {seed}, first test set)")
    print(f"data: {np.median(real_distances) / sigma:.4f}")
    samples = [real]
    recipes = {**SUBJECT, **CURVE}
    for solver in ("midpoint_2", "midpoint_4", REFERENCE):
        points = endpoint(model, starts, recipes[solver]).numpy()
        distances = np.sort(target_distance(points, "moons"))
        error = np.abs(distances - real_distances).mean() / sigma
        expected = scores[solver]["true_width_w1_sigma"]["by_seed_and_cloud"][0][0]
        if not np.isclose(error, expected, atol=1e-4, rtol=0):
            raise ValueError(f"Width error differs from the archived value for {solver}.")
        print(f"{solver}: {np.median(distances) / sigma:.4f}")
        samples.append(points)
    return samples


def draw(samples):
    titles = ("Data", "Midpoint, 2 calls", "Midpoint, 4 calls", "Fine RK4")
    colors = ("#303942", BLUE, ORANGE, ORANGE)
    points = np.concatenate(samples)
    lower = points.min(axis=0) - 0.07
    upper = points.max(axis=0) + 0.07
    fig, axes = plt.subplots(1, 4, figsize=(5.55, 1.14))
    for ax, cloud, title, color in zip(axes, samples, titles, colors, strict=True):
        ax.scatter(*cloud.T, s=0.65, linewidths=0, color=color, alpha=0.65)
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal")
        ax.set_title(title, fontsize=9, pad=3)
        ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.83, wspace=0.06)
    save(fig, "course_moon_steps.pdf")


if __name__ == "__main__":
    torch.set_num_threads(1)
    configure_report_fonts()
    draw(moon_samples(read_config(RESULTS / "moon_flow_reference.json")))
