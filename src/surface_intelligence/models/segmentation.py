"""U-Net/ResNet34 and Torchvision DeepLabV3/ResNet50 models."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, ResNet50_Weights, resnet34
from torchvision.models.segmentation import deeplabv3_resnet50


class UpBlock(nn.Module):
    def __init__(self, input_channels: int, skip_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels + skip_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.layers(torch.cat([x, skip], dim=1))


class UNetResNet34(nn.Module):
    """U-Net decoder with a ResNet34 ImageNet encoder."""

    def __init__(self, num_classes: int = 3, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        encoder = resnet34(weights=weights)
        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 64)
        self.classifier = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_size = x.shape[-2:]
        stem = self.relu(self.bn1(self.conv1(x)))
        layer1 = self.layer1(self.maxpool(stem))
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        layer4 = self.layer4(layer3)

        x = self.up4(layer4, layer3)
        x = self.up3(x, layer2)
        x = self.up2(x, layer1)
        x = self.up1(x, stem)
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.classifier(x)


def create_model(name: str, num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """Create a supported segmentation architecture."""
    if name == "unet":
        return UNetResNet34(num_classes=num_classes, pretrained=pretrained)
    if name == "deeplabv3":
        backbone_weights = ResNet50_Weights.DEFAULT if pretrained else None
        return deeplabv3_resnet50(
            weights=None,
            weights_backbone=backbone_weights,
            num_classes=num_classes,
            aux_loss=False,
        )
    raise ValueError(f"Unsupported model '{name}'. Choose 'unet' or 'deeplabv3'.")


def get_logits(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    output = model(images)
    return output["out"] if isinstance(output, dict) else output
