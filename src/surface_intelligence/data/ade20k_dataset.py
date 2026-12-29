"""ADE20K semantic masks converted to wall, floor and background labels."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from surface_intelligence.data.augmentations import augment_pair


ADE20K_LABELS = {"wall": 1, "floor": 4}
IGNORE_INDEX = 255
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class ADE20KSurfaceDataset(Dataset):
    """Load official ADEChallengeData2016 semantic segmentation files.

    Source ID 0 is void/ignored. Source ID 1 is wall and ID 4 is floor.
    All other annotated source classes are grouped as project background.
    """

    def __init__(
        self,
        image_dir: str | Path,
        annotation_dir: str | Path,
        image_size: int = 512,
        augmentation: str | None = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.annotation_dir = Path(annotation_dir)
        self.image_size = int(image_size)
        self.augmentation = augmentation

        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")
        if not self.annotation_dir.is_dir():
            raise FileNotFoundError(
                f"Annotation directory does not exist: {self.annotation_dir}"
            )
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32")

        paths = sorted(
            path for path in self.image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        self.samples = []
        missing_masks = []
        for image_path in paths:
            relative_path = image_path.relative_to(self.image_dir)
            mask_path = self.annotation_dir / relative_path.with_suffix(".png")
            if mask_path.is_file():
                self.samples.append((image_path, mask_path, relative_path.as_posix()))
            else:
                missing_masks.append(relative_path.as_posix())

        if missing_masks:
            preview = ", ".join(missing_masks[:5])
            raise ValueError(
                f"{len(missing_masks)} images have no matching PNG mask. Examples: {preview}"
            )
        if not self.samples:
            raise ValueError(
                f"No matching ADE20K image and PNG mask pairs found in "
                f"{self.image_dir} and {self.annotation_dir}"
            )

        self.images = [{"file_name": sample[2]} for sample in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _semantic_mask(mask_path: Path) -> Image.Image:
        with Image.open(mask_path) as source:
            source_mask = np.asarray(source)

        if source_mask.ndim != 2:
            raise ValueError(
                f"ADE20K label mask must contain indexed class IDs, not RGB values: {mask_path}"
            )

        semantic = np.zeros(source_mask.shape, dtype=np.uint8)
        semantic[source_mask == 0] = IGNORE_INDEX
        semantic[source_mask == ADE20K_LABELS["wall"]] = 1
        semantic[source_mask == ADE20K_LABELS["floor"]] = 2
        return Image.fromarray(semantic)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path, _ = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        mask = self._semantic_mask(mask_path)
        if image.size != mask.size:
            raise ValueError(f"Image and annotation dimensions do not match: {image_path}")

        size = (self.image_size, self.image_size)
        image = image.resize(size, Image.Resampling.BILINEAR)
        mask = mask.resize(size, Image.Resampling.NEAREST)

        if self.augmentation:
            image, mask = augment_pair(
                image, mask, self.augmentation, mask_fill_value=IGNORE_INDEX
            )

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image_array = (image_array - mean) / std
        image_tensor = torch.from_numpy(image_array.transpose(2, 0, 1).copy()).float()
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy()).long()
        return image_tensor, mask_tensor
