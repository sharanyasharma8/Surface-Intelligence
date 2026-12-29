"""Per-image evaluation, condition summaries and visual failure cases."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from surface_intelligence.evaluation.metrics import (
    metrics_from_confusion_matrix,
    update_confusion_matrix,
)
from surface_intelligence.models.segmentation import get_logits


METRIC_FIELDS = (
    "wall_iou",
    "wall_dice",
    "floor_iou",
    "floor_dice",
    "foreground_macro_iou",
    "foreground_macro_dice",
)


@torch.no_grad()
def evaluate_with_per_image(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    num_classes: int = 3,
) -> tuple[dict, list[dict]]:
    """Return aggregate metrics and one metric record per image."""
    model.eval()
    aggregate = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    records = []
    dataset_images = getattr(loader.dataset, "images", [])

    image_index = 0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        predictions = get_logits(model, images).argmax(dim=1)
        aggregate = update_confusion_matrix(
            aggregate, masks, predictions, num_classes, ignore_index=255
        )

        for batch_index in range(images.shape[0]):
            sample_matrix = torch.zeros(
                (num_classes, num_classes), dtype=torch.int64, device=device
            )
            sample_matrix = update_confusion_matrix(
                sample_matrix,
                masks[batch_index],
                predictions[batch_index],
                num_classes,
                ignore_index=255,
            )
            sample_metrics = metrics_from_confusion_matrix(
                sample_matrix, ("background", "wall", "floor")
            )
            per_class = sample_metrics["per_class"]
            filename = (
                dataset_images[image_index]["file_name"]
                if image_index < len(dataset_images)
                else f"image_{image_index:06d}"
            )
            records.append(
                {
                    "index": image_index,
                    "filename": filename,
                    "wall_iou": per_class["wall"]["iou"],
                    "wall_dice": per_class["wall"]["dice"],
                    "floor_iou": per_class["floor"]["iou"],
                    "floor_dice": per_class["floor"]["dice"],
                    "foreground_macro_iou": sample_metrics["foreground_macro_iou"],
                    "foreground_macro_dice": sample_metrics["foreground_macro_dice"],
                }
            )
            image_index += 1

    overall = metrics_from_confusion_matrix(
        aggregate, ("background", "wall", "floor")
    )
    return overall, records


def read_condition_tags(path: str | Path) -> dict[str, list[str]]:
    """Read manual condition tags from filename,conditions CSV columns."""
    tags: dict[str, list[str]] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "filename" not in reader.fieldnames:
            raise ValueError("Condition CSV must contain a 'filename' column")
        if "conditions" not in reader.fieldnames:
            raise ValueError("Condition CSV must contain a 'conditions' column")
        for row in reader:
            filename = (row.get("filename") or "").strip()
            conditions = [
                value.strip().lower()
                for value in (row.get("conditions") or "").replace(",", ";").split(";")
                if value.strip()
            ]
            if filename and conditions:
                tags[filename] = conditions
    return tags


def summarize_conditions(records: list[dict], tags: dict[str, list[str]]) -> dict:
    """Summarize mean per-image metrics for each manually assigned condition."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        for condition in tags.get(record["filename"], []):
            grouped[condition].append(record)

    summary = {}
    for condition, items in sorted(grouped.items()):
        summary[condition] = {
            "images": len(items),
            **{
                field: float(np.mean([item[field] for item in items]))
                for field in METRIC_FIELDS
            },
        }
    return summary


def write_per_image_csv(records: list[dict], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["index", "filename", *METRIC_FIELDS]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def _overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    colors = np.zeros_like(image, dtype=np.uint8)
    colors[mask == 1] = (245, 90, 70)
    colors[mask == 2] = (70, 150, 245)
    active = (mask == 1) | (mask == 2)
    result = image.copy()
    result[active] = (
        image[active].astype(np.float32) * 0.5
        + colors[active].astype(np.float32) * 0.5
    ).astype(np.uint8)
    return result


@torch.no_grad()
def save_failure_cases(
    model: torch.nn.Module,
    dataset,
    records: list[dict],
    device: torch.device,
    output_dir: str | Path,
    limit: int = 20,
) -> list[str]:
    """Save side-by-side panels for the lowest-scoring images."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    saved = []

    for record in sorted(records, key=lambda item: item["foreground_macro_iou"])[:limit]:
        image_tensor, target_tensor = dataset[int(record["index"])]
        logits = get_logits(model, image_tensor.unsqueeze(0).to(device))
        prediction = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        image = image_tensor.cpu().permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = np.clip((image * std + mean) * 255.0, 0, 255).astype(np.uint8)
        target = target_tensor.cpu().numpy().astype(np.uint8)

        panels = [
            Image.fromarray(image),
            Image.fromarray(_overlay(image, target)),
            Image.fromarray(_overlay(image, prediction)),
        ]
        width, height = panels[0].size
        canvas = Image.new("RGB", (width * 3, height + 28), "white")
        draw = ImageDraw.Draw(canvas)
        for index, (panel, label) in enumerate(
            zip(panels, ("Input", "Ground truth", "Prediction"), strict=True)
        ):
            canvas.paste(panel, (index * width, 28))
            draw.text((index * width + 8, 7), label, fill="black")

        filename = Path(record["filename"]).stem
        output_path = output_dir / f"{int(record['index']):05d}_{filename}.png"
        canvas.save(output_path)
        saved.append(str(output_path))

    return saved
