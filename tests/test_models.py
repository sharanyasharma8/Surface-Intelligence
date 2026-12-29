import pytest
import torch

from surface_intelligence.models.segmentation import create_model


@pytest.mark.parametrize("name", ["unet", "deeplabv3"])
def test_model_output_shape(name):
    model = create_model(name, num_classes=3, pretrained=False).eval()
    inputs = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        outputs = model(inputs)
    assert tuple(outputs.shape) == (1, 3, 64, 64)
