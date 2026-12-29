"""Run the full architecture and augmentation comparison."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from surface_intelligence.data.factory import (
    create_evaluation_dataset,
    create_train_validation_subsets,
)
from surface_intelligence.evaluation.benchmarking import benchmark_forward_pass
from surface_intelligence.evaluation.failure_analysis import (
    evaluate_with_per_image,
    read_condition_tags,
    save_failure_cases,
    summarize_conditions,
    write_per_image_csv,
)
from surface_intelligence.inference.predictor import load_checkpoint
from surface_intelligence.models.segmentation import create_model
from surface_intelligence.training.engine import seed_everything, train_model


MODELS = ("unet", "deeplabv3")
AUGMENTATIONS = ("baseline", "photometric", "robust")


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def write_summary(rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    fields = [
        "model",
        "augmentation",
        "best_validation_foreground_macro_iou",
        "test_foreground_macro_iou",
        "test_foreground_macro_dice",
        "test_wall_iou",
        "test_floor_iou",
        "benchmark_latency_ms_mean",
        "benchmark_throughput_images_per_second",
        "peak_gpu_memory_mb",
    ]
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--output", default="results")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument(
        "--augmentations", nargs="+", choices=AUGMENTATIONS, default=list(AUGMENTATIONS)
    )
    parser.add_argument("--failure-limit", type=int, default=20)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    settings = config["training"]
    seed = int(settings["seed"])
    device_setting = settings.get("device", "auto")
    device = torch.device(
        "cuda" if device_setting == "auto" and torch.cuda.is_available()
        else "cpu" if device_setting == "auto" else device_setting
    )
    output_root = Path(args.output)
    test_dataset = create_evaluation_dataset(config, "test")
    test_loader = DataLoader(
        test_dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["workers"],
        pin_memory=device.type == "cuda",
    )
    sample_images, _ = next(iter(test_loader))
    benchmark_settings = config.get("benchmark", {})
    warmup = int(benchmark_settings.get("warmup", 10))
    iterations = int(benchmark_settings.get("iterations", 50))
    rows = []

    for model_name in args.models:
        for augmentation in args.augmentations:
            print(f"\nStarting {model_name} with {augmentation} augmentation")
            seed_everything(seed)
            train_data, valid_data = create_train_validation_subsets(
                config, augmentation
            )
            generator = torch.Generator().manual_seed(seed)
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
                model_name,
                config["classes"]["count"],
                pretrained=bool(settings["pretrained"]),
            ).to(device)

            run_dir = output_root / f"{model_name}-{augmentation}"
            run_config = dict(config)
            run_config["run"] = {
                "model": model_name,
                "augmentation": augmentation,
                "seed": seed,
            }
            training_summary = train_model(
                model, train_loader, valid_loader, run_config,
                model_name, run_dir, device
            )

            best_model, checkpoint_config, checkpoint_device = load_checkpoint(
                run_dir / "best.pt", device=device
            )
            benchmark = benchmark_forward_pass(
                best_model, sample_images, checkpoint_device,
                warmup=warmup, iterations=iterations
            )
            metrics, records = evaluate_with_per_image(
                best_model, test_loader, checkpoint_device,
                int(checkpoint_config["classes"]["count"])
            )

            evaluation_dir = run_dir / "test"
            evaluation_dir.mkdir(parents=True, exist_ok=True)
            with (evaluation_dir / "metrics.json").open("w", encoding="utf-8") as handle:
                json.dump(metrics, handle, indent=2)
            with (evaluation_dir / "benchmark.json").open("w", encoding="utf-8") as handle:
                json.dump(benchmark, handle, indent=2)
            write_per_image_csv(records, evaluation_dir / "per-image-metrics.csv")
            save_failure_cases(
                best_model, test_dataset, records, checkpoint_device,
                evaluation_dir / "failure_cases", limit=max(0, args.failure_limit)
            )

            tags_path = Path("data/condition_tags.csv")
            if tags_path.is_file():
                condition_summary = summarize_conditions(
                    records, read_condition_tags(tags_path)
                )
                with (evaluation_dir / "condition-summary.json").open(
                    "w", encoding="utf-8"
                ) as handle:
                    json.dump(condition_summary, handle, indent=2)

            wall = metrics["per_class"]["wall"]
            floor = metrics["per_class"]["floor"]
            row = {
                "model": model_name,
                "augmentation": augmentation,
                **training_summary,
                "test_foreground_macro_iou": metrics["foreground_macro_iou"],
                "test_foreground_macro_dice": metrics["foreground_macro_dice"],
                "test_wall_iou": wall["iou"],
                "test_wall_dice": wall["dice"],
                "test_floor_iou": floor["iou"],
                "test_floor_dice": floor["dice"],
                "test_images": len(records),
                "benchmark_latency_ms_mean": benchmark["latency_ms_mean"],
                "benchmark_throughput_images_per_second": (
                    benchmark["throughput_images_per_second"]
                ),
                "peak_gpu_memory_mb": benchmark["peak_gpu_memory_mb"],
                "device": benchmark["device_name"],
                "checkpoint": str(run_dir / "best.pt"),
            }
            rows.append(row)
            write_summary(rows, output_root / "experiment-matrix")
            print(json.dumps(row, indent=2))

    print(f"\nExperiment matrix saved to {output_root / 'experiment-matrix'}")


if __name__ == "__main__":
    main()
