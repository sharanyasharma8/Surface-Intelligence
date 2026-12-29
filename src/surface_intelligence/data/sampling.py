"""Deterministic dataset sampling helpers."""

import torch
from torch.utils.data import Subset


def sample_subset(dataset, limit: int | None, seed: int):
    """Return a deterministic subset while preserving sample metadata."""
    if limit is None:
        return dataset
    if limit < 1:
        raise ValueError("Sample limits must be positive")

    count = min(len(dataset), limit)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    subset = Subset(dataset, indices)
    if hasattr(dataset, "images"):
        subset.images = [dataset.images[index] for index in indices]
    if hasattr(dataset, "samples"):
        subset.samples = [dataset.samples[index] for index in indices]
    return subset
