"""Create datasets and deterministic train/validation subsets."""

import torch
from torch.utils.data import Subset

from surface_intelligence.data.ade20k_dataset import ADE20KSurfaceDataset
from surface_intelligence.data.coco_dataset import CocoSurfaceDataset


def create_dataset(config: dict, split: str, augmentation: str | None = None):
    data = config["data"]
    image_path = data[f"{split}_images"]
    annotation_path = data[f"{split}_annotations"]
    image_size = int(config["training"]["image_size"])
    dataset_format = data.get("format", "coco")

    if dataset_format == "ade20k":
        return ADE20KSurfaceDataset(
            image_path, annotation_path, image_size, augmentation
        )
    if dataset_format == "coco":
        return CocoSurfaceDataset(
            image_path, annotation_path, image_size, augmentation
        )
    raise ValueError(f"Unsupported dataset format: {dataset_format}")


def create_train_validation_subsets(config: dict, augmentation: str):
    """Use supplied COCO splits or split only the ADE20K training source."""
    data = config["data"]
    if (
        data.get("format", "coco") == "coco"
        and data.get("valid_images")
        and data.get("valid_annotations")
    ):
        train = create_dataset(config, "train", augmentation=augmentation)
        validation = create_dataset(config, "valid")
        return train, validation

    full_train = create_dataset(config, "train", augmentation=augmentation)
    full_validation = create_dataset(config, "train", augmentation=None)
    fraction = float(data.get("validation_fraction", 0.1))
    if not 0.0 < fraction < 1.0:
        raise ValueError("data.validation_fraction must be between 0 and 1")
    if len(full_train) < 2:
        raise ValueError("At least two training images are required for an internal split")

    validation_count = max(1, round(len(full_train) * fraction))
    validation_count = min(validation_count, len(full_train) - 1)
    generator = torch.Generator().manual_seed(int(config["training"]["seed"]))
    indices = torch.randperm(len(full_train), generator=generator).tolist()
    validation_indices = indices[:validation_count]
    train_indices = indices[validation_count:]
    return Subset(full_train, train_indices), Subset(full_validation, validation_indices)


def create_evaluation_dataset(config: dict, split: str):
    if split == "valid" and config["data"].get("format") == "ade20k":
        _, validation = create_train_validation_subsets(config, "baseline")
        return validation
    if split not in ("valid", "test"):
        raise ValueError("Evaluation split must be 'valid' or 'test'")
    return create_dataset(config, split)
