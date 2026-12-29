"""Build a Markdown report from a complete six-run experiment matrix."""

import json
from pathlib import Path

MODELS = ("unet", "deeplabv3")
AUGMENTATIONS = ("baseline", "photometric", "robust")


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_report(results_dir: Path) -> str:
    summary_path = results_dir / "experiment-matrix" / "summary.json"
    config_path = results_dir / "run-config.json"
    if not summary_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("The experiment summary and run configuration are required.")

    rows = read_json(summary_path)
    run_data = read_json(config_path)
    expected = {(model, aug) for model in MODELS for aug in AUGMENTATIONS}
    found = {(row.get("model"), row.get("augmentation")) for row in rows}
    missing = sorted(expected - found)
    if missing:
        raise ValueError("Missing experiment rows: " + ", ".join(f"{m}/{a}" for m, a in missing))

    for row in rows:
        run_dir = results_dir / f"{row['model']}-{row['augmentation']}"
        required = [
            run_dir / "best.pt",
            run_dir / "history.json",
            run_dir / "test" / "metrics.json",
            run_dir / "test" / "benchmark.json",
            run_dir / "test" / "per-image-metrics.csv",
        ]
        if any(not path.is_file() for path in required):
            raise ValueError(f"Run is incomplete: {row['model']}/{row['augmentation']}")

    rows = sorted(rows, key=lambda row: row["test_foreground_macro_iou"], reverse=True)
    winner = rows[0]
    run = run_data.get("run", {})
    config = run_data.get("config", {})
    selection_path = results_dir / "selected-checkpoint" / "selection.json"
    selection = read_json(selection_path) if selection_path.is_file() else None
    lines = [
        "# Surface Intelligence: Experiment Report",
        "",
        "## Run configuration",
        "",
        f"- Dataset format: {config.get('data', {}).get('format', 'unknown')}",
        f"- Device: {run.get('device', 'unknown')}",
        f"- CPU threads: {run.get('torch_cpu_threads', 'unknown')}",
        f"- Train images per run: {run.get('max_train_images', 'full selected split')}",
        f"- Model-selection images: {run.get('max_validation_images', 'full selected split')}",
        f"- Held-out evaluation images: {run.get('max_test_images', 'full held-out split')}",
        f"- Epochs: {run.get('epochs', 'unknown')}",
        f"- Image size: {run.get('image_size', 'unknown')}",
        f"- Batch size: {run.get('batch_size', 'unknown')}",
        f"- Pretrained encoders: {run.get('pretrained', 'unknown')}",
        f"- Seed: {run.get('seed', 'unknown')}",
        "",
        "## Checkpoint selection",
        "",
        (
            f"Selected on validation foreground macro IoU: {selection['model']} "
            f"with {selection['augmentation']} augmentation "
            f"({selection['validation_foreground_macro_iou']:.4f})."
            if selection else "No validation-selected checkpoint metadata was supplied."
        ),
        "",
        "Held-out evaluation scores below are descriptive and were not used for checkpoint selection.",
        "",
        "## Comparative results",
        "",
        "| Model | Augmentation | Wall IoU | Floor IoU | Foreground mIoU | Foreground Dice | Mean latency (ms) | Images/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['augmentation']} | "
            f"{row['test_wall_iou']:.4f} | {row['test_floor_iou']:.4f} | "
            f"{row['test_foreground_macro_iou']:.4f} | "
            f"{row['test_foreground_macro_dice']:.4f} | "
            f"{row['benchmark_latency_ms_mean']:.2f} | "
            f"{row['benchmark_throughput_images_per_second']:.2f} |"
        )

    lookup = {(row["model"], row["augmentation"]): row for row in rows}
    lines.extend(
        [
            "",
            "## Augmentation deltas",
            "",
            "| Model | Photometric minus baseline mIoU | Robust minus baseline mIoU |",
            "|---|---:|---:|",
        ]
    )
    for model in MODELS:
        baseline = lookup[(model, "baseline")]["test_foreground_macro_iou"]
        photometric = lookup[(model, "photometric")]["test_foreground_macro_iou"]
        robust = lookup[(model, "robust")]["test_foreground_macro_iou"]
        lines.append(f"| {model} | {photometric - baseline:+.4f} | {robust - baseline:+.4f} |")

    lines.extend(
        [
            "",
            "## Descriptive observation",
            "",
            f"The highest observed foreground macro IoU was {winner['test_foreground_macro_iou']:.4f} "
            f"for {winner['model']} with {winner['augmentation']} augmentation.",
            "",
            "This is descriptive on the held-out sample only. It is not used for checkpoint selection or tuning.",
            "",
            "## Failure analysis",
            "",
            "Per-image scores and failure panels are stored in each run's test directory. "
            "Condition summaries below use a manually reviewed 32-image sample. Tags are descriptive visual annotations, not additional pixel-level ground truth.",
            "",
        ]
    )

    condition_rows = []
    for row in rows:
        condition_path = (
            results_dir / f"{row['model']}-{row['augmentation']}"
            / "test" / "condition-summary.json"
        )
        if condition_path.is_file():
            summary = read_json(condition_path)
            for condition, values in sorted(summary.items()):
                condition_rows.append(
                    (row["model"], row["augmentation"], condition, values)
                )

    if condition_rows:
        lines.extend(
            [
                "| Model | Augmentation | Condition | Images | Foreground mIoU |",
                "|---|---|---|---:|---:|",
            ]
        )
        for model, augmentation, condition, values in condition_rows:
            lines.append(
                f"| {model} | {augmentation} | {condition} "
                f"| {values['images']} | {values['foreground_macro_iou']:.4f} |"
            )
        lines.append("")
    else:
        lines.extend(["No reviewed condition summaries were produced for this run.", ""])

    material_metadata_path = results_dir / "material-comparison" / "metadata.json"
    if material_metadata_path.is_file():
        material = read_json(material_metadata_path)
        lines.extend(
            [
                "## Material mapping comparison",
                "",
                f"- Image: {material['image']}",
                f"- Surface: {material['surface']}",
                f"- Ground-truth versus predicted mask IoU: {material['surface_mask_iou']:.4f}",
                f"- Ground-truth versus predicted mask Dice: {material['surface_mask_dice']:.4f}",
                f"- Geometry: {material['corners_source']}",
                f"- Texture: {material['texture']}",
                "",
                "The renderer held the homography, texture and blending settings fixed. Only the surface mask changed. This is a controlled pipeline comparison, not a photorealism evaluation.",
                "",
            ]
        )

    lines.extend(
        [
            "## Interpretation limits",
            "",
            "- ADE20K is a general scene-parsing dataset, not a specialist material-visualization dataset.",
            "- Sample size, epochs and input resolution must be considered when interpreting results.",
            "- Other annotated ADE20K classes are grouped as background; void pixels are ignored.",
            "- Timing measures model forward execution only, excluding preprocessing and rendering.",
            "- CPU timing is not a GPU benchmark.",
            "- A single homography models one planar surface, not a full 3D room.",
            "- Full-scale claims require the full dataset, target GPU and complete training budget.",
            "",
        ]
    )
    return "\n".join(lines)
