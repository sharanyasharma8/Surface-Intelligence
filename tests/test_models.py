import pytest
import torch

from surface_intelligence.models.segmentation import create_model
from surface_intelligence.training.losses import segmentation_loss


@pytest.mark.parametrize("name", ["unet", "deeplabv3"])
def test_model_output_shape(name):
    model = create_model(name, num_classes=3, pretrained=False).eval()
    inputs = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        outputs = model(inputs)
    assert tuple(outputs.shape) == (1, 3, 64, 64)


@pytest.mark.parametrize("name", ["unet", "deeplabv3"])
def test_model_supports_a_training_update(name):
    model = create_model(name, num_classes=3, pretrained=False).train()
    inputs = torch.randn(2, 3, 64, 64)
    targets = torch.randint(0, 3, (2, 64, 64))

    outputs = model(inputs)
    loss = segmentation_loss(outputs, targets, num_classes=3)
    loss.backward()

    assert torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in model.parameters())
