"""COCO polygon instance annotations converted to semantic wall/floor masks."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from surface_intelligence.data.augmentations import augment_pair


CLASS_NAMES = ("background", "wall", "floor")
CLASS_IDS = {"background": 0, "wall": 1, "floor": 2}


class CocoSurfaceDataset(Dataset):
    """Load COCO polygon annotations as three-class semantic masks.

    Wall and floor polygons become labels 1 and 2. Everything else is class 0.
    Only polygon segmentations are accepted; COCO RLE annotations are rejected.
    """

    def __init__(
        self,
        image_dir: str | Path,
        annotation_file: str | Path,
        image_size: int = 512,
        augmentation: str | None = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.annotation_file = Path(annotation_file)
        self.image_size = int(image_size)
        self.augmentation = augmentation

        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")
        if not self.annotation_file.is_file():
            raise FileNotFoundError(f"COCO annotation file does not exist: {self.annotation_file}")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32")

        with self.annotation_file.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        self.images = data.get("images", [])
        self.annotations_by_image: dict[int, list[dict]] = {}
        for annotation in data.get("annotations", []):
            self.annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)

        self.category_ids: dict[int, int] = {}
        for category in data.get("categories", []):
            name = str(category.get("name", "")).strip().lower()
            if name in CLASS_IDS:
                self.category_ids[int(category["id"])] = CLASS_IDS[name]

        found = set(self.category_ids.values())
        if 1 not in found or 2 not in found:
            raise ValueError(
                "COCO categories must include both 'wall' and 'floor'. "
                f"Found category mapping: {self.category_ids}"
            )
        if not self.images:
            raise ValueError("The COCO annotation file contains no images")

        missing_images = [
            item["file_name"] for item in self.images
            if not (self.image_dir / item["file_name"]).is_file()
        ]
        if missing_images:
            preview = ", ".join(missing_images[:5])
            raise FileNotFoundError(
                f"{len(missing_images)} COCO images are missing. Examples: {preview}"
            )

    def __len__(self) -> int:
        return len(self.images)

    def _make_mask(self, image_info: dict) -> Image.Image:
        width = int(image_info["width"])
        height = int(image_info["height"])
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        image_id = int(image_info["id"])

        for annotation in self.annotations_by_image.get(image_id, []):
            class_id = self.category_ids.get(int(annotation.get("category_id", -1)), 0)
            if class_id == 0:
                continue
            segmentation = annotation.get("segmentation")
            if not isinstance(segmentation, list):
                raise ValueError(
                    "Only COCO polygon segmentations are supported. "
                    "RLE annotations need conversion before loading."
                )
            for polygon in segmentation:
                if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                    continue
                points = [
                    (float(polygon[index]), float(polygon[index + 1]))
                    for index in range(0, len(polygon), 2)
                ]
                draw.polygon(points, fill=class_id)

        return mask

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        info = self.images[index]
        image_path = self.image_dir / info["file_name"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        expected_size = (int(info["width"]), int(info["height"]))
        if image.size != expected_size:
            raise ValueError(
                f"Image dimensions {image.size} do not match COCO metadata "
                f"{expected_size}: {image_path}"
            )
        mask = self._make_mask(info)

        size = (self.image_size, self.image_size)
        image = image.resize(size, Image.Resampling.BILINEAR)
        mask = mask.resize(size, Image.Resampling.NEAREST)

        if self.augmentation:
            image, mask = augment_pair(image, mask, self.augmentation)

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = (image_array - np.array([0.485, 0.456, 0.406])) / np.array(
            [0.229, 0.224, 0.225]
        )
        image_tensor = torch.from_numpy(image_array.transpose(2, 0, 1).copy()).float()
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy()).long()
        return image_tensor, mask_tensor
