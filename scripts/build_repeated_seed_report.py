"""Write the repeated-seed research report."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    summary_path = results / "aggregate" / "repeated-seed-summary.json"
    with summary_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    lines = [
        "# Surface Intelligence: repeated-seed validation report",
        "",
        "## Scope",
        "",
        f"- Seeds: {', '.join(str(seed) for seed in data['seeds'])}",
        f"- Full held-out images per run: {data['full_heldout_image_count']}",
        f"- Hierarchical paired bootstrap iterations: {data['bootstrap_iterations']}",
        f"- Training images: {data['training_configuration']['train_images']}",
        f"- Model-selection images: {data['training_configuration']['model_selection_images']}",
        f"- Epochs: {data['training_configuration']['epochs']}",
        f"- Input resolution: {data['training_configuration']['image_size']} px",
        f"- Batch size: {data['training_configuration']['batch_size']}",
        f"- Pretrained encoders: {data['training_configuration']['pretrained']}",
        f"- Device: {data['training_configuration']['device']}",
        "",
        "## Full held-out evaluation",
        "",
        "| Model | Augmentation | Images | Foreground mIoU mean ± SD | Foreground Dice | Wall IoU | Floor IoU | Latency ms | Images/s | Peak GPU MB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = sorted(
        data["aggregate_rows"],
        key=lambda row: row["full_foreground_macro_iou_mean"],
        reverse=True,
    )
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['augmentation']} "
            f"| {row['full_heldout_images']} "
            f"| {row['full_foreground_macro_iou_mean']:.4f} ± {row['full_foreground_macro_iou_sd']:.4f} "
            f"| {row['full_foreground_macro_dice_mean']:.4f} "
            f"| {row['full_wall_iou_mean']:.4f} ± {row['full_wall_iou_sd']:.4f} "
            f"| {row['full_floor_iou_mean']:.4f} ± {row['full_floor_iou_sd']:.4f} "
            f"| {row['latency_ms_mean']:.2f} ± {row['latency_ms_sd']:.2f} "
            f"| {row['throughput_images_per_second_mean']:.2f} "
            f"| {row['peak_gpu_memory_mb_mean']:.1f} |"
        )

    lines.extend([
        "",
        "## Paired per-image analysis",
        "",
        "Intervals resample both training seeds and the same held-out images. They quantify variation across the specified training seeds and held-out images; they do not include dataset-source uncertainty.",
        "",
        "| Contrast | Mean difference | 95% hierarchical bootstrap interval |",
        "|---|---:|---:|",
    ])
    for name, value in data["paired_per_image_bootstrap"].items():
        lines.append(
            f"| {name} | {value['mean']:+.4f} "
            f"| [{value['ci95'][0]:+.4f}, {value['ci95'][1]:+.4f}] |"
        )

    lines.extend([
        "",
        "## Validation checkpoint selection",
        "",
        "| Seed | Model | Augmentation | Validation foreground mIoU |",
        "|---:|---|---|---:|",
    ])
    for seed, selection in data["selections"].items():
        lines.append(
            f"| {seed} | {selection['model']} | {selection['augmentation']} "
            f"| {selection['validation_foreground_macro_iou']:.4f} |"
        )

    lines.extend([
        "",
        "## Interpretation and limitations",
        "",
        "The complete ADE20K labelled validation partition was evaluated for every architecture/augmentation/seed combination using the training configuration recorded above.",
        "",
        "Latency measures model forward execution only. It excludes image decoding, preprocessing, postprocessing and material rendering. GPU memory reports peak allocated CUDA memory when a CUDA device was used.",
        "",
        "ADE20K is a general scene-parsing dataset, not a specialist interior-material dataset. Non-wall/floor classes are mapped to background and void pixels are ignored.",
        "",
        "## Reproduction",
        "",
        "See the Kaggle GPU notebook, full-scale protocol and configuration files in the repository.",
        "",
    ])
    output = results / "aggregate" / "REPEATED_SEED_REPORT.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {output}")


if __name__ == "__main__":
    main()
