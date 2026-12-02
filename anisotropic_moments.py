"""Match train-only cluster moments of short-rollout endpoint samples."""

from time import perf_counter

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from torch import nn

from train import synchronize


MODES = ("anisotropic", "spherical")
K = 16
_TEMPERATURE = 1.5
_SHRINKAGE = 0.05
_RIDGE = 0.0001
_FEATURE_LIMIT = 4.0
_SECOND_WEIGHT = 0.5


def local_geometry(train, seed):
    dimensions = train.shape[1]
    fit = MiniBatchKMeans(n_clusters=K, batch_size=2048, n_init=3,
                         random_state=seed).fit(train)
    sizes = np.bincount(fit.labels_, minlength=K)
    priors = (sizes + 1) / (len(train) + K)
    global_scale = float(np.mean((train - train.mean(axis=0))**2))
    if global_scale <= 0:
        raise ValueError("Local moments require nonzero training variance.")
    identity = np.eye(dimensions)
    centers, whiteners, spheres, log_determinants = [], [], [], []
    for index in range(K):
        observations = np.asarray(train[fit.labels_ == index], dtype=np.float64)
        if len(observations) == 0:
            centers.append(fit.cluster_centers_[index])
            whiteners.append(identity / np.sqrt(global_scale))
            spheres.append(1 / np.sqrt(global_scale))
            log_determinants.append(dimensions * np.log(global_scale))
            continue
        center = observations.mean(axis=0)
        offsets = observations - center
        covariance = offsets.T @ offsets / max(len(offsets) - 1, 1)
        radius_squared = float(np.trace(covariance) / dimensions)
        regularized = ((1 - _SHRINKAGE) * covariance
                       + (_SHRINKAGE * radius_squared + _RIDGE * global_scale) * identity)
        roots, axes = np.linalg.eigh(regularized)
        centers.append(center)
        whiteners.append((axes / np.sqrt(roots)) @ axes.T)
        spheres.append(1 / np.sqrt(roots.mean()))
        log_determinants.append(np.log(roots).sum())
    return tuple(np.asarray(part, dtype=np.float32) for part in (
        centers, whiteners, spheres, np.log(priors) - 0.5 * np.array(log_determinants),
    )), sizes, global_scale


class LocalMomentPenalty(nn.Module):
    def __init__(self, geometry, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown cluster frame {mode!r}.")
        self.mode = mode
        centers, whiteners, sphere_scales, logit_offsets = geometry
        for key, array in zip(("centers", "whiteners", "sphere_scales", "logit_offsets"),
                              (centers, whiteners, sphere_scales, logit_offsets), strict=True):
            self.register_buffer(key, torch.from_numpy(array))
        clusters, dimensions = centers.shape
        self.register_buffer("target_mass", torch.zeros(clusters))
        self.register_buffer("target_first", torch.zeros(clusters, dimensions))
        self.register_buffer("target_second", torch.zeros(clusters, dimensions, dimensions))

    def features(self, points):
        offsets = (points[:, None, :] - self.centers).transpose(0, 1)
        whitened = torch.bmm(offsets, self.whiteners)
        energy = whitened.square().sum(dim=-1).clamp_max(1e4 * points.shape[1])
        logits = self.logit_offsets[:, None] - energy / (2 * _TEMPERATURE)
        # The same anisotropic routing is used in the spherical ablation.
        responsibility = logits.softmax(dim=0)
        raw = whitened if self.mode == "anisotropic" else offsets * self.sphere_scales[:, None, None]
        return responsibility, _FEATURE_LIMIT * (raw / _FEATURE_LIMIT).tanh()

    def moment_sums(self, points):
        responsibility, features = self.features(points)
        weighted = features * responsibility[:, :, None]
        return (responsibility.sum(dim=1), weighted.sum(dim=1),
                torch.bmm(features.transpose(1, 2), weighted))

    @torch.no_grad()
    def observe_train(self, observations, device):
        for batch in np.array_split(observations, max(1, (len(observations) + 2047) // 2048)):
            points = torch.as_tensor(batch, dtype=torch.float32, device=device)
            mass, first, second = self.moment_sums(points)
            self.target_mass.add_(mass)
            self.target_first.add_(first)
            self.target_second.add_(second)
        for tensor in (self.target_mass, self.target_first, self.target_second):
            tensor.div_(len(observations))

    def forward(self, points):
        # Joint weighted moments avoid divisions by tiny generated cell counts.
        mass, first, second = [value / len(points) for value in self.moment_sums(points)]
        baseline = self.target_mass.clamp_min(1 / (4 * len(self.target_mass)))
        weight = baseline.reciprocal()
        mass_loss = ((mass - self.target_mass).square() * weight).sum()
        first_loss = ((first - self.target_first).square().mean(dim=1) * weight).sum()
        second_loss = ((second - self.target_second).square().sum(dim=(1, 2)) * weight).sum() / points.shape[1]
        return mass_loss + first_loss + _SECOND_WEIGHT * second_loss, (mass_loss, first_loss, second_loss)


def fit_penalty(train, split_seed, mode, device):
    if len(train) < K:
        raise ValueError(f"At least {K} training records are needed for local moments.")
    synchronize(device)
    before = perf_counter()
    geometry, counts, variance = local_geometry(train, split_seed)
    penalty = LocalMomentPenalty(geometry, mode).to(device)
    penalty.observe_train(train, device)
    synchronize(device)
    return penalty, {
        "setup_seconds": perf_counter() - before,
        "mode": mode,
        "clusters": K,
        "prototype_seed": split_seed,
        "train_only_records": len(train),
        "cluster_fit_counts": counts.tolist(),
        "target_soft_mass": penalty.target_mass.cpu().tolist(),
        "prior_pseudocount": 1,
        "temperature": _TEMPERATURE,
        "routing_logits": "log(prior) - 0.5 logdet(covariance) - Mahalanobis^2 / (2 T)",
        "routing_energy_cap_per_dimension": 1e4,
        "covariance_shrinkage_to_cell_trace": _SHRINKAGE,
        "covariance_ridge_times_training_variance": _RIDGE,
        "training_coordinate_variance": variance,
        "feature_map": f"z -> {_FEATURE_LIMIT} tanh(z/{_FEATURE_LIMIT})",
        "frame": "cell covariance inverse square root" if mode == "anisotropic" else "cell trace radius",
        "normalization": "squared joint-moment errors weighted by reciprocal max(target mass,1/(4K)); "
                         "first and second sums divided by ambient dimension",
        "second_moment_weight": _SECOND_WEIGHT,
    }
