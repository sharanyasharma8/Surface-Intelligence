"""Single-image model loading and prediction."""

from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image

from surface_intelligence.models.segmentation import create_model, get_logits


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict, torch.device]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    config = checkpoint["config"]
    model = create_model(
        checkpoint["model_name"],
        num_classes=int(config["classes"]["count"]),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, config, device


def prepare_image_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    """Resize and ImageNet-normalize one RGB image into an NCHW tensor."""
    resized = image.convert("RGB").resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    values = np.asarray(resized, dtype=np.float32) / 255.0
    values = (values - np.array([0.485, 0.456, 0.406])) / np.array(
        [0.229, 0.224, 0.225]
    )
    tensor = torch.from_numpy(values.transpose(2, 0, 1).copy()).float()
    return tensor.unsqueeze(0)


@torch.no_grad()
def predict_image(
    model: torch.nn.Module,
    image: Image.Image,
    device: torch.device,
    image_size: int,
) -> tuple[np.ndarray, float]:
    original_size = image.size
    tensor = prepare_image_tensor(image, image_size).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    logits = get_logits(model, tensor)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    mask = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    mask_image = Image.fromarray(mask).resize(original_size, Image.Resampling.NEAREST)
    return np.asarray(mask_image, dtype=np.uint8), elapsed_ms
