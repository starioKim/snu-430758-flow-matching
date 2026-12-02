"""Cache the official Fashion-MNIST files and decode one split at a time."""

import argparse
import gzip
import hashlib
import json
import struct
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import numpy as np


SOURCE_URL = "https://github.com/zalandoresearch/fashion-mnist/blob/master/README.md#get-the-data"
KERAS_MANIFEST_URL = "https://github.com/keras-team/keras/blob/master/keras/src/datasets/fashion_mnist.py"
MIRRORS = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
)
DEFAULT_CACHE = Path(__file__).resolve().parent / "reproduction/overnight/datasets/fashion_mnist"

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
    receipt = {
        "dataset": "Fashion-MNIST",
        "dataset_sha256": DATASET_SHA256,
        "dataset_sha256_rule": "SHA-256 of ASCII lines '<sha256>  <filename>\\n' in filename order.",
        "source_url": SOURCE_URL,
        "sha256_manifest_url": KERAS_MANIFEST_URL,
        "distribution_bases": MIRRORS,
        "files": {name: {"md5": hashes[0], "sha256": hashes[1]} for name, hashes in COMPRESSED_HASHES.items()},
        "split_shapes": {"train": [60000, 28, 28], "test": [10000, 28, 28]},
    }
    temporary = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache, prefix="receipt.",
                                            suffix=".tmp", delete=False)
    path = Path(temporary.name)
    try:
        with temporary:
            json.dump(receipt, temporary, indent=2)
            temporary.write("\n")
        path.replace(cache / "receipt.json")
    finally:
        path.unlink(missing_ok=True)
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


def load_training(cache_dir):
    """Decode the official training split only."""
    return load_split(cache_dir, "train", 60000)


def load_test(cache_dir):
    """Decode the official test split after the caller has locked its policy."""
    return load_split(cache_dir, "t10k", 10000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    digest = prepare(args.cache)
    print(f"Verified Fashion-MNIST cache {args.cache} ({digest}).")
