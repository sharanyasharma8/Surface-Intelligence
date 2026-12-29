"""U-Net/ResNet34 and DeepLabV3+/ResNet50 segmentation models."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, ResNet50_Weights, resnet34, resnet50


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
        return self.layers(torch.cat((x, skip), dim=1))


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


def conv_bn_relu(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    padding: int = 0,
    dilation: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=padding,
            dilation=dilation, bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class AtrousSpatialPyramidPooling(nn.Module):
    """Multi-scale context block used by DeepLabV3+."""

    def __init__(self, in_channels: int, out_channels: int = 256) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                conv_bn_relu(in_channels, out_channels, 1),
                conv_bn_relu(in_channels, out_channels, 3, padding=6, dilation=6),
                conv_bn_relu(in_channels, out_channels, 3, padding=12, dilation=12),
                conv_bn_relu(in_channels, out_channels, 3, padding=18, dilation=18),
            ]
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        features = [branch(x) for branch in self.branches]
        pooled = self.pool(x)
        pooled = F.interpolate(pooled, size=size, mode="bilinear", align_corners=False)
        return self.project(torch.cat((*features, pooled), dim=1))


class DeepLabV3PlusResNet50(nn.Module):
    """DeepLabV3+ with a ResNet50 encoder and low-level feature decoder."""

    def __init__(self, num_classes: int = 3, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        encoder = resnet50(
            weights=weights,
            replace_stride_with_dilation=(False, False, True),
        )
        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        self.aspp = AtrousSpatialPyramidPooling(2048, 256)
        self.low_level_projection = conv_bn_relu(256, 48, 1)
        self.decoder = nn.Sequential(
            conv_bn_relu(304, 256, 3, padding=1),
            conv_bn_relu(256, 256, 3, padding=1),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_size = x.shape[-2:]
        features = self.relu(self.bn1(self.conv1(x)))
        features = self.maxpool(features)
        low_level = self.layer1(features)
        features = self.layer2(low_level)
        features = self.layer3(features)
        features = self.layer4(features)

        high_level = self.aspp(features)
        high_level = F.interpolate(
            high_level, size=low_level.shape[-2:], mode="bilinear", align_corners=False
        )
        low_level = self.low_level_projection(low_level)
        decoded = self.decoder(torch.cat((high_level, low_level), dim=1))
        return F.interpolate(decoded, size=output_size, mode="bilinear", align_corners=False)


def create_model(name: str, num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """Create one of the two research architectures."""
    if name == "unet":
        return UNetResNet34(num_classes=num_classes, pretrained=pretrained)
    if name == "deeplabv3":
        return DeepLabV3PlusResNet50(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported model '{name}'. Choose 'unet' or 'deeplabv3'.")


def get_logits(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    return model(images)
