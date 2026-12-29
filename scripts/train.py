"""Train a segmentation model."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from surface_intelligence.data.factory import create_train_validation_subsets
from surface_intelligence.models.segmentation import create_model
from surface_intelligence.training.engine import seed_everything, train_model


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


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

    train_data, valid_data = create_train_validation_subsets(
        config, augmentation=args.augmentation
    )
    generator = torch.Generator().manual_seed(int(settings["seed"]))
    loader_options = {
        "batch_size": settings["batch_size"],
        "num_workers": settings["workers"],
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        train_data, shuffle=True, generator=generator, **loader_options
    )
    valid_loader = DataLoader(
        valid_data, shuffle=False, **loader_options
    )

    model = create_model(
        args.model, config["classes"]["count"], pretrained=bool(settings["pretrained"])
    ).to(device)
    output = args.output or f"results/{args.model}-{args.augmentation}"
    summary = train_model(
        model, train_loader, valid_loader, config, args.model, output, device
    )
    print(summary)


if __name__ == "__main__":
    main()
