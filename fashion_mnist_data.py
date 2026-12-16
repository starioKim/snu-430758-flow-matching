"""Verify Fashion-MNIST files and fit the frozen training-only PCA and radius profiles."""

import gzip
import hashlib
import struct
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

from flow import ROOT

SOURCE = ROOT / "results/overnight/fashion/midpoint_mass.json"
SPLIT = "fashion_confirm_cpu_global/split_indices.npz"
DATASET = "datasets/fashion_mnist"
DIMENSIONS = 32
CALIBRATION_COUNT = 2048
CALIBRATION_SEED = 2828721

MIRRORS = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
)

# The first digest is published by Zalando; the second is pinned by Keras.
COMPRESSED_HASHES = {
    "train-images-idx3-ubyte.gz": (
        "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    ),
    "train-labels-idx1-ubyte.gz": (
        "25c81989df183df01b3e8a0aad5dffbe",
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    ),
    "t10k-images-idx3-ubyte.gz": (
        "bef4ecab320f06d8554ea6380940ec79",
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    ),
    "t10k-labels-idx1-ubyte.gz": (
        "bb300cfdad3c16e7a12a480ee83cd310",
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    ),
}
_MANIFEST = "".join(f"{hashes[1]}  {name}\n" for name, hashes in sorted(COMPRESSED_HASHES.items()))
DATASET_SHA256 = hashlib.sha256(_MANIFEST.encode("ascii")).hexdigest()


def checksums(path):
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def fetch(path, expected):
    errors = []
    for base in MIRRORS:
        origin = base + path.name
        temporary = None
        try:
            with urlopen(origin, timeout=120) as incoming, tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=path.name + ".", suffix=".download", delete=False
            ) as outgoing:
                temporary = Path(outgoing.name)
                for block in iter(lambda: incoming.read(1 << 20), b""):
                    outgoing.write(block)
            if checksums(temporary) != expected:
                raise ValueError("The downloaded file differs from the upstream MD5/SHA-256 manifest.")
            temporary.replace(path)
            return
        except (OSError, HTTPException, ValueError) as error:
            errors.append(f"{origin} ({error})")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise OSError(f"Could not verify {path.name} from either distribution: {' | '.join(errors)}")


def prepare(cache_dir):
    """Verify all compressed inputs without decoding training or held-out images."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    for name, expected in COMPRESSED_HASHES.items():
        path = cache / name
        if not path.is_file() or checksums(path) != expected:
            fetch(path, expected)
    return DATASET_SHA256


def read_idx(path, header, shape):
    if checksums(path) != COMPRESSED_HASHES[path.name]:
        raise ValueError(f"{path} does not match the official compressed manifest.")
    expected_header = struct.pack(f">{len(header)}I", *header)
    expected_size = int(np.prod(shape))
    with gzip.open(path, "rb") as source:
        if source.read(len(expected_header)) != expected_header:
            raise ValueError(f"{path} has an unexpected IDX magic or shape.")
        payload = source.read(expected_size + 1)
    if len(payload) != expected_size:
        raise ValueError(f"{path} has an unexpected IDX payload length.")
    return np.frombuffer(payload, dtype=np.uint8).reshape(shape)


def load_split(cache_dir, prefix, count):
    cache = Path(cache_dir)
    images = read_idx(cache / f"{prefix}-images-idx3-ubyte.gz", (2051, count, 28, 28), (count, 28, 28))
    labels = read_idx(cache / f"{prefix}-labels-idx1-ubyte.gz", (2049, count), (count,))
    if labels.max() > 9:
        raise ValueError("Expected Fashion-MNIST category labels 0 through 9.")
    return images, labels


def array_digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def flatten(images):
    return images.reshape(-1, 28 * 28).astype(np.float32) / 255


def calibration_indices(indices, labels):
    """Draw a class-stratified calibration set using largest-remainder allocation."""
    rng = np.random.default_rng(CALIBRATION_SEED)
    by_class = [indices[labels[indices] == label] for label in range(10)]
    desired = CALIBRATION_COUNT * np.array([len(bucket) for bucket in by_class]) / len(indices)
    take = np.floor(desired).astype(int)
    remainder = CALIBRATION_COUNT - take.sum()
    take[np.argsort(-(desired - take), kind="stable")[:remainder]] += 1
    selected = np.concatenate([rng.choice(bucket, size=size, replace=False)
                               for bucket, size in zip(by_class, take, strict=True)])
    return rng.permutation(selected)


class RadiusProfile:
    def __init__(self, anchors):
        self.anchors = torch.from_numpy(np.ascontiguousarray(anchors))
        self.anchor_squared = self.anchors.square().sum(dim=1)

    def radii(self, points):
        with torch.no_grad():
            distance_squared = points.square().sum(dim=1, keepdim=True) + self.anchor_squared
            distance_squared.addmm_(points, self.anchors.T, alpha=-2)
            nearest = distance_squared.argmin(dim=1)
        return torch.linalg.vector_norm(points - self.anchors[nearest], dim=1)

    def batched_radii(self, features):
        points = torch.from_numpy(np.ascontiguousarray(features))
        with torch.no_grad():
            return torch.cat([self.radii(batch) for batch in points.split(512)]).numpy()


def prepare_training(root, protocol):
    """Verify all split IDs, then fit PCA without using anchors or calibration/selection rows."""
    from sklearn.decomposition import PCA

    if prepare(root / DATASET) != protocol["dataset_sha256"]:
        raise ValueError("Unexpected Fashion-MNIST source files.")
    pixels, labels = load_split(root / DATASET, "train", 60000)
    with np.load(root / SPLIT, allow_pickle=False) as archive:
        original_train, selection, anchors = (archive[key] for key in ("train", "selection", "anchors"))
    without_anchors = original_train[~np.isin(original_train, anchors)]
    calibration = calibration_indices(without_anchors, labels)
    fit_rows = without_anchors[~np.isin(without_anchors, calibration)]
    sets = {"fit": fit_rows, "anchors": anchors, "calibration": calibration, "selection": selection}
    expected = protocol["preprocessing"]
    for name, rows in sets.items():
        if array_digest(rows) != expected["split_indices"][name]["sha256"]:
            raise ValueError(f"Unexpected training split for {name}.")
    if not np.array_equal(np.sort(np.concatenate(list(sets.values()))), np.arange(60000)):
        raise ValueError("Fitting, anchors, calibration and selection must partition the training rows.")

    pca = PCA(n_components=DIMENSIONS, svd_solver="randomized", random_state=610714)
    train_pixels = flatten(pixels[fit_rows])
    pca.fit(train_pixels)
    latent = pca.transform(train_pixels)
    scale = float(np.sqrt(np.mean(latent**2)))
    train = np.ascontiguousarray(latent / scale)
    profile = RadiusProfile(pca.transform(flatten(pixels[anchors])) / scale)
    calibration_radii = profile.batched_radii(pca.transform(flatten(pixels[calibration])) / scale)
    radius_scale = float(np.sqrt(np.mean(calibration_radii**2)))
    coordinate_variance = float(np.mean((train - train.mean(axis=0))**2))
    if not np.isfinite([scale, radius_scale, coordinate_variance]).all() or min(scale, radius_scale, coordinate_variance) <= 0:
        raise ValueError("Expected finite positive PCA and radius scales.")
    train_radii = profile.batched_radii(train)
    arrays = {"pca_components": pca.components_, "pca_mean": pca.mean_, "training_radius_pool": train_radii}
    for name, array in arrays.items():
        if array_digest(array) != expected[f"{name}_sha256"]:
            raise ValueError(f"Prepared training data differ in {name}.")
    pack = {"train": train, "radii": train_radii, "anchors": profile.anchors.numpy(),
            "variance": coordinate_variance, "radius_scale": radius_scale}
    return pca, scale, pack
