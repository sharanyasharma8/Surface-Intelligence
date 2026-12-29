"""Run the architecture and augmentation comparison."""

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
from surface_intelligence.data.sampling import sample_subset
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
        "train_images",
        "model_selection_images",
        "test_images",
        "epochs",
        "image_size",
        "batch_size",
        "pretrained",
        "seed",
        "device",
        "benchmark_latency_ms_mean",
        "benchmark_latency_ms_median",
        "benchmark_latency_ms_p90",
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
    parser.add_argument("--max-train-images", type=int, default=None)
    parser.add_argument("--max-validation-images", type=int, default=None)
    parser.add_argument("--max-test-images", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--pretrained", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--failure-limit", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--test-seed", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    settings = config["training"]
    if args.epochs is not None:
        settings["epochs"] = args.epochs
    if args.image_size is not None:
        settings["image_size"] = args.image_size
    if args.batch_size is not None:
        settings["batch_size"] = args.batch_size
    if args.pretrained is not None:
        settings["pretrained"] = args.pretrained
    if args.device is not None:
        settings["device"] = args.device

    if settings["epochs"] < 1 or settings["image_size"] < 32 or settings["batch_size"] < 1:
        raise ValueError("Epochs, batch size and image size must be positive (image size >= 32)")
    for limit in (
        args.max_train_images,
        args.max_validation_images,
        args.max_test_images,
    ):
        if limit is not None and limit < 1:
            raise ValueError("Sample limits must be positive")
    if args.failure_limit < 0:
        raise ValueError("failure-limit cannot be negative")

    settings["seed"] = int(settings["seed"] if args.seed is None else args.seed)
    seed = settings["seed"]
    test_seed = args.test_seed if args.test_seed is not None else seed + 3000
    if seed < 0 or test_seed < 0:
        raise ValueError("Seeds must be non-negative")
    device_setting = settings.get("device", "auto")
    device = torch.device(
        "cuda" if device_setting == "auto" and torch.cuda.is_available()
        else "cpu" if device_setting == "auto" else device_setting
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)

    output_root = Path(args.output)
    test_dataset = create_evaluation_dataset(config, "test")
    test_dataset = sample_subset(test_dataset, args.max_test_images, test_seed)
    if len(test_dataset) == 0:
        raise ValueError("The held-out evaluation split is empty")

    test_loader = DataLoader(
        test_dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["workers"],
        pin_memory=device.type == "cuda",
    )
    sample_images, _ = next(iter(test_loader))
    benchmark_settings = config.get("benchmark", {})
    warmup = (
        args.warmup if args.warmup is not None
        else int(benchmark_settings.get("warmup", 10))
    )
    iterations = (
        args.iterations if args.iterations is not None
        else int(benchmark_settings.get("iterations", 50))
    )
    if warmup < 0 or iterations < 1:
        raise ValueError("Warm-up cannot be negative and iterations must be positive")

    run_settings = {
        "models": args.models,
        "augmentations": args.augmentations,
        "max_train_images": args.max_train_images,
        "max_validation_images": args.max_validation_images,
        "max_test_images": args.max_test_images,
        "epochs": settings["epochs"],
        "image_size": settings["image_size"],
        "batch_size": settings["batch_size"],
        "pretrained": settings["pretrained"],
        "seed": seed,
        "test_seed": test_seed,
        "device": str(device),
        "torch_cpu_threads": torch.get_num_threads(),
        "benchmark_warmup": warmup,
        "benchmark_iterations": iterations,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "run-config.json").open("w", encoding="utf-8") as handle:
        json.dump({"config": config, "run": run_settings}, handle, indent=2)

    summary_path = output_root / "experiment-matrix" / "summary.json"
    rows = []
    if args.resume and summary_path.is_file():
        with summary_path.open("r", encoding="utf-8") as handle:
            rows = json.load(handle)

    for model_name in args.models:
        for augmentation in args.augmentations:
            print(f"\nStarting {model_name} with {augmentation} augmentation")
            seed_everything(seed)
            train_data, valid_data = create_train_validation_subsets(
                config, augmentation
            )
            train_data = sample_subset(train_data, args.max_train_images, seed + 1000)
            valid_data = sample_subset(
                valid_data, args.max_validation_images, seed + 2000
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
            run_dir.mkdir(parents=True, exist_ok=True)
            run_config = dict(config)
            run_config["run"] = {
                **run_settings,
                "model": model_name,
                "augmentation": augmentation,
                "train_images": len(train_data),
                "model_selection_images": len(valid_data),
                "test_images": len(test_dataset),
            }
            with (run_dir / "config.json").open("w", encoding="utf-8") as handle:
                json.dump(run_config, handle, indent=2)

            training_summary = train_model(
                model, train_loader, valid_loader, run_config,
                model_name, run_dir, device, resume=args.resume
            )
            del model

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
                evaluation_dir / "failure_cases", limit=args.failure_limit
            )

            tags_path = Path("configs/condition_tags.csv")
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
                "train_images": len(train_data),
                "model_selection_images": len(valid_data),
                "test_images": len(records),
                "epochs": settings["epochs"],
                "image_size": settings["image_size"],
                "batch_size": settings["batch_size"],
                "pretrained": settings["pretrained"],
                "seed": seed,
                "device": benchmark["device_name"],
                "benchmark_latency_ms_mean": benchmark["latency_ms_mean"],
                "benchmark_latency_ms_median": benchmark["latency_ms_median"],
                "benchmark_latency_ms_p90": benchmark["latency_ms_p90"],
                "benchmark_throughput_images_per_second": (
                    benchmark["throughput_images_per_second"]
                ),
                "peak_gpu_memory_mb": benchmark["peak_gpu_memory_mb"],
                "checkpoint": str(run_dir / "best.pt"),
            }
            rows = [
                existing for existing in rows
                if (existing["model"], existing["augmentation"])
                != (model_name, augmentation)
            ]
            rows.append(row)
            write_summary(rows, output_root / "experiment-matrix")
            print(json.dumps(row, indent=2))
            del best_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\nExperiment matrix saved to {output_root / 'experiment-matrix'}")


if __name__ == "__main__":
    main()
