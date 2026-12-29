"""Train a segmentation model."""

import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from surface_intelligence.data.coco_dataset import CocoSurfaceDataset
from surface_intelligence.models.segmentation import create_model
from surface_intelligence.training.engine import seed_everything, train_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--model", choices=("unet", "deeplabv3"), required=True)
    parser.add_argument(
        "--augmentation", choices=("baseline", "photometric", "robust"), required=True
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    settings = config["training"]
    config["run"] = {"model": args.model, "augmentation": args.augmentation}
    seed_everything(int(settings["seed"]))
    device_name = settings.get("device", "auto")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )

    train_data = CocoSurfaceDataset(
        config["data"]["train_images"], config["data"]["train_annotations"],
        settings["image_size"], augmentation=args.augmentation
    )
    valid_data = CocoSurfaceDataset(
        config["data"]["valid_images"], config["data"]["valid_annotations"],
        settings["image_size"]
    )
    train_loader = DataLoader(
        train_data, batch_size=settings["batch_size"], shuffle=True,
        num_workers=settings["workers"], pin_memory=device.type == "cuda"
    )
    valid_loader = DataLoader(
        valid_data, batch_size=settings["batch_size"], shuffle=False,
        num_workers=settings["workers"], pin_memory=device.type == "cuda"
    )

    model = create_model(
        args.model, config["classes"]["count"], pretrained=bool(settings["pretrained"])
    ).to(device)
    output = args.output or f"results/{args.model}-{args.augmentation}"
    summary = train_model(model, train_loader, valid_loader, config, args.model, output, device)
    print(summary)


if __name__ == "__main__":
    main()
