import hashlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np


DEFAULT_DUPLICATE_THRESHOLD = 0.98
Encoder = Callable[[list[np.ndarray]], np.ndarray]


def weights_path() -> Path:
    """Use the standard Torch Hub cache without importing PyTorch for offline checks."""
    cache = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache"))
    home = Path(os.environ.get("TORCH_HOME", cache / "torch"))
    return home.expanduser() / "hub/checkpoints/resnet18-f37072fd.pth"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_encoder(download: bool = False) -> Encoder | None:
    """Load one pretrained CPU model for the dataset, downloading only by request."""
    checkpoint = weights_path()
    if not checkpoint.is_file() and not download:
        return None

    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1
    if checkpoint.is_file():
        if not sha256(checkpoint).startswith("f37072fd"):
            raise ValueError(f"Invalid ResNet-18 checkpoint hash: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    else:
        state = weights.get_state_dict(check_hash=True, weights_only=True, map_location="cpu")

    model = resnet18(weights=None)
    model.load_state_dict(state)
    return make_encoder(model, weights.transforms())


def make_encoder(model, preprocess) -> Encoder:
    """Replace classification with one normalized feature vector per BGR frame."""
    import torch

    model.fc = torch.nn.Identity()
    model.eval()

    @torch.inference_mode()
    def extract_embeddings(frames):
        inputs = []
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inputs.append(preprocess(torch.from_numpy(rgb).permute(2, 0, 1)))
        features = model(torch.stack(inputs))
        return torch.nn.functional.normalize(features, dim=1).cpu().numpy()

    return extract_embeddings


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(norm) or norm == 0:
        raise ValueError("Expected a finite, nonzero embedding vector")
    return vector / norm


class VideoEmbedding:
    """Pool unit frame features with equal weight, retaining at most one batch."""

    def __init__(self, encode: Encoder, batch_size: int = 8):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.encode = encode
        self.batch_size = batch_size
        self._frames = []
        self._total = None

    def add(self, frame: np.ndarray) -> None:
        self._frames.append(frame)
        if len(self._frames) == self.batch_size:
            self._flush()

    def _flush(self) -> None:
        if self._frames:
            batch_sum = self.encode(self._frames).sum(axis=0, dtype=np.float64)
            self._total = batch_sum if self._total is None else self._total + batch_sum
            self._frames.clear()

    def finish(self) -> np.ndarray | None:
        self._flush()
        # Normalizing the sum is equivalent to normalizing the mean.
        return None if self._total is None else _unit_vector(self._total)


@dataclass(frozen=True)
class DuplicatePair:
    video_a: str
    video_b: str
    match_type: str
    cosine_similarity: float | None


def find_duplicates(
    embeddings: Mapping[str, np.ndarray],
    threshold: float = DEFAULT_DUPLICATE_THRESHOLD,
    *,
    hashes: Mapping[str, str] | None = None,
) -> list[DuplicatePair]:
    """Compare each distinct pair once, keeping byte matches separate from candidates."""
    if not 0 <= threshold <= 1:
        raise ValueError("--duplicate-threshold must be between 0 and 1")
    hashes = hashes or {}
    vectors = {name: _unit_vector(vector) for name, vector in embeddings.items()}
    pairs = []
    for a, b in combinations(sorted(vectors.keys() | hashes.keys()), 2):
        similarity = None
        if a in vectors and b in vectors:
            similarity = float(np.clip(vectors[a] @ vectors[b], -1, 1))
        if a in hashes and b in hashes and hashes[a] == hashes[b]:
            pairs.append(DuplicatePair(a, b, "exact_copy", similarity))
        elif similarity is not None and similarity > threshold:
            pairs.append(DuplicatePair(a, b, "candidate", similarity))
    return pairs
