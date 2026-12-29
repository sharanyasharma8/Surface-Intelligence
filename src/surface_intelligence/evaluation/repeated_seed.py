"""Summarize full held-out metrics across seeds and paired image bootstrap intervals."""

import csv
import json
from pathlib import Path

import numpy as np

MODELS = ("unet", "deeplabv3")
AUGMENTATIONS = ("baseline", "photometric", "robust")


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_per_image(path: Path) -> dict[str, dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        row["filename"]: {
            "foreground_macro_iou": float(row["foreground_macro_iou"]),
        }
        for row in rows
    }


def hierarchical_bootstrap(
    values: np.ndarray,
    rng: np.random.Generator,
    iterations: int = 10000,
) -> dict:
    seed_count, image_count = values.shape
    means = []
    batch_size = 200
    for start in range(0, iterations, batch_size):
        current = min(batch_size, iterations - start)
        seed_indices = rng.integers(0, seed_count, size=(current, seed_count))
        image_indices = rng.integers(0, image_count, size=(current, image_count))
        sampled = values[seed_indices[:, :, None], image_indices[:, None, :]]
        means.append(sampled.mean(axis=(1, 2)))
    boot_means = np.concatenate(means)
    return {
        "mean": float(values.mean()),
        "ci95": [float(value) for value in np.quantile(boot_means, [0.025, 0.975])],
        "seed_count": seed_count,
        "image_count": image_count,
        "bootstrap_iterations": iterations,
    }


def aggregate_repeated_seeds(
    results_root: Path,
    seeds: list[int],
    iterations: int = 10000,
) -> dict:
    if len(seeds) < 2:
        raise ValueError("At least two seeds are required for repeated-seed analysis")

    run_rows = {}
    per_image = {}
    selections = {}
    filenames = None

    for seed in seeds:
        seed_dir = results_root / f"seed-{seed}"
        summary_path = seed_dir / "experiment-matrix" / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing seed summary: {summary_path}")
        rows = read_json(summary_path)
        found = {(row["model"], row["augmentation"]) for row in rows}
        expected = {(model, aug) for model in MODELS for aug in AUGMENTATIONS}
        if found != expected:
            raise ValueError(f"Seed {seed} does not contain all six experiments")

        selection_path = seed_dir / "selected-checkpoint" / "selection.json"
        selections[str(seed)] = read_json(selection_path)

        for row in rows:
            key = (row["model"], row["augmentation"])
            eval_dir = (
                results_root / "full-heldout"
                / f"seed-{seed}-{row['model']}-{row['augmentation']}"
            )
            if not (eval_dir / "metrics.json").is_file():
                eval_dir = seed_dir / f"{row['model']}-{row['augmentation']}" / "test"
            metric_path = eval_dir / "metrics.json"
            image_path = eval_dir / "per-image-metrics.csv"
            if not metric_path.is_file() or not image_path.is_file():
                raise FileNotFoundError(
                    f"Missing full held-out evaluation for seed {seed}, "
                    f"{row['model']}/{row['augmentation']}"
                )
            metrics = read_json(metric_path)
            images = read_per_image(image_path)
            current_filenames = tuple(sorted(images))
            if filenames is None:
                filenames = current_filenames
            elif current_filenames != filenames:
                raise ValueError("Full held-out evaluations do not use the same image set")

            run_rows.setdefault(key, []).append({
                "seed": seed,
                "heldout_foreground_macro_iou": row["test_foreground_macro_iou"],
                "validation_foreground_macro_iou": (
                    row["best_validation_foreground_macro_iou"]
                ),
                "full_foreground_macro_iou": metrics["foreground_macro_iou"],
                "full_foreground_macro_dice": metrics["foreground_macro_dice"],
                "full_wall_iou": metrics["per_class"]["wall"]["iou"],
                "full_floor_iou": metrics["per_class"]["floor"]["iou"],
                "full_wall_dice": metrics["per_class"]["wall"]["dice"],
                "full_floor_dice": metrics["per_class"]["floor"]["dice"],
                "evaluation_images": len(images),
                "train_images": row["train_images"],
                "model_selection_images": row["model_selection_images"],
                "epochs": row["epochs"],
                "image_size": row["image_size"],
                "batch_size": row.get("batch_size"),
                "pretrained": row.get("pretrained", False),
                "device": row["device"],
                "latency_ms_mean": row["benchmark_latency_ms_mean"],
                "throughput_images_per_second": row["benchmark_throughput_images_per_second"],
                "peak_gpu_memory_mb": row.get("peak_gpu_memory_mb", 0.0),
            })
            per_image.setdefault(key, []).append(images)

    rng = np.random.default_rng(20261229)
    aggregate_rows = []
    detail_rows = {}
    image_arrays = {}

    for key in sorted(run_rows):
        values = run_rows[key]
        full_iou = np.array([row["full_foreground_macro_iou"] for row in values])
        full_dice = np.array([row["full_foreground_macro_dice"] for row in values])
        wall_iou = np.array([row["full_wall_iou"] for row in values])
        floor_iou = np.array([row["full_floor_iou"] for row in values])
        names = filenames or ()
        image_values = np.array([
            [images[name]["foreground_macro_iou"] for name in names]
            for images in per_image[key]
        ], dtype=np.float64)
        image_arrays[key] = image_values
        image_interval = hierarchical_bootstrap(image_values, rng, iterations)

        aggregate_rows.append({
            "model": key[0],
            "augmentation": key[1],
            "seed_count": len(seeds),
            "full_heldout_images": values[0]["evaluation_images"],
            "full_foreground_macro_iou_mean": float(full_iou.mean()),
            "full_foreground_macro_iou_sd": float(full_iou.std(ddof=1)),
            "full_foreground_macro_dice_mean": float(full_dice.mean()),
            "full_wall_iou_mean": float(wall_iou.mean()),
            "full_wall_iou_sd": float(wall_iou.std(ddof=1)),
            "full_floor_iou_mean": float(floor_iou.mean()),
            "full_floor_iou_sd": float(floor_iou.std(ddof=1)),
            "latency_ms_mean": float(np.mean([row["latency_ms_mean"] for row in values])),
            "latency_ms_sd": float(np.std([row["latency_ms_mean"] for row in values], ddof=1)),
            "throughput_images_per_second_mean": float(np.mean([
                row["throughput_images_per_second"] for row in values
            ])),
            "peak_gpu_memory_mb_mean": float(np.mean([
                row["peak_gpu_memory_mb"] for row in values
            ])),
            "per_image_foreground_iou_bootstrap": image_interval,
        })
        detail_rows[f"{key[0]}-{key[1]}"] = values

    paired = {}
    for model in MODELS:
        baseline = image_arrays[(model, "baseline")]
        for augmentation in ("photometric", "robust"):
            delta = image_arrays[(model, augmentation)] - baseline
            paired[f"{model}:{augmentation}-minus-baseline"] = hierarchical_bootstrap(
                delta, rng, iterations
            )
    for augmentation in AUGMENTATIONS:
        delta = (
            image_arrays[("unet", augmentation)]
            - image_arrays[("deeplabv3", augmentation)]
        )
        paired[f"unet-minus-deeplabv3:{augmentation}"] = hierarchical_bootstrap(
            delta, rng, iterations
        )

    result = {
        "seeds": seeds,
        "bootstrap_seed": 20261229,
        "bootstrap_iterations": iterations,
        "full_heldout_image_count": len(filenames or ()),
        "selections": selections,
        "training_configuration": {
            "train_images": run_rows[(MODELS[0], AUGMENTATIONS[0])][0]["train_images"],
            "model_selection_images": run_rows[(MODELS[0], AUGMENTATIONS[0])][0]["model_selection_images"],
            "epochs": run_rows[(MODELS[0], AUGMENTATIONS[0])][0]["epochs"],
            "image_size": run_rows[(MODELS[0], AUGMENTATIONS[0])][0]["image_size"],
            "batch_size": run_rows[(MODELS[0], AUGMENTATIONS[0])][0]["batch_size"],
            "pretrained": run_rows[(MODELS[0], AUGMENTATIONS[0])][0]["pretrained"],
            "device": run_rows[(MODELS[0], AUGMENTATIONS[0])][0]["device"],
        },
        "aggregate_rows": aggregate_rows,
        "paired_per_image_bootstrap": paired,
        "run_details": detail_rows,
    }

    output_dir = results_root / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "repeated-seed-summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    fields = [
        "model", "augmentation", "seed_count", "full_heldout_images",
        "full_foreground_macro_iou_mean", "full_foreground_macro_iou_sd",
        "full_foreground_macro_dice_mean",
        "latency_ms_mean", "latency_ms_sd", "throughput_images_per_second_mean",
        "full_wall_iou_mean", "full_wall_iou_sd",
        "full_floor_iou_mean", "full_floor_iou_sd",
        "peak_gpu_memory_mb_mean",
    ]
    with (output_dir / "repeated-seed-summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in aggregate_rows:
            writer.writerow({field: row.get(field) for field in fields})
    return result
