import torch
from PIL import Image

from surface_intelligence.inference.predictor import prepare_image_tensor


def test_prepare_image_tensor_resizes_and_normalizes():
    image = Image.new("RGB", (80, 40), (128, 128, 128))

    tensor = prepare_image_tensor(image, image_size=32)

    assert tuple(tensor.shape) == (1, 3, 32, 32)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
