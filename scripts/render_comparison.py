"""Compare material rendering from ground-truth and predicted surface masks."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from surface_intelligence.data.factory import create_evaluation_dataset
from surface_intelligence.evaluation.material_comparison import (
    binary_overlap_metrics,
    corners_from_mask,
    create_procedural_tile_texture,
)
from surface_intelligence.inference.predictor import load_checkpoint, predict_image
from surface_intelligence.rendering.material import render_material


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image-filename", required=True)
    parser.add_argument("--surface", choices=("wall", "floor"), default="floor")
    parser.add_argument("--output", default="results/material-comparison")
    args = parser.parse_args()

    dataset = create_evaluation_dataset(
        __import__("yaml").safe_load(Path(args.config).read_text(encoding="utf-8")),
        "test",
    )
    match = next(
        (
            sample
            for sample in dataset.samples
            if Path(sample[2]).name == args.image_filename
        ),
        None,
    )
    if match is None:
        raise FileNotFoundError(
            f"Image {args.image_filename} was not found in the held-out dataset."
        )

    image_path, annotation_path, filename = match
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    target_mask_image = dataset._semantic_mask(annotation_path)
    target = np.asarray(target_mask_image, dtype=np.uint8)
    class_id = 2 if args.surface == "floor" else 1
    valid = target != 255
    target_surface = (target == class_id) & valid
    if int(target_surface.sum()) < 100:
        raise ValueError(
            f"Ground-truth {args.surface} region is too small for a useful rendering."
        )

    model, config, device = load_checkpoint(args.checkpoint)
    prediction, latency = predict_image(
        model, image, device, int(config["training"]["image_size"])
    )
    predicted_surface = (prediction == class_id) & valid
    metrics = binary_overlap_metrics(target_surface, predicted_surface)

    corners = corners_from_mask(target_surface)
    texture = create_procedural_tile_texture()
    original = np.asarray(image)
    target_render = render_material(
        original, target_surface.astype(np.uint8), texture, corners,
        tile_size=128, opacity=0.9, lighting_strength=0.3
    )

    prediction_status = "rendered"
    try:
        prediction_render = render_material(
            original, predicted_surface.astype(np.uint8), texture, corners,
            tile_size=128, opacity=0.9, lighting_strength=0.3
        )
    except ValueError as error:
        prediction_render = original.copy()
        prediction_status = str(error)

    panels = [
        Image.fromarray(original),
        Image.fromarray(target_render),
        Image.fromarray(prediction_render),
    ]
    width, height = panels[0].size
    canvas = Image.new("RGB", (width * 3, height + 32), "white")
    draw = ImageDraw.Draw(canvas)
    labels = ("Input", "Ground-truth mask render", "Predicted mask render")
    for index, (panel, label) in enumerate(zip(panels, labels, strict=True)):
        canvas.paste(panel, (index * width, 32))
        draw.text((index * width + 8, 9), label, fill="black")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_output = output_dir / "material-mask-comparison.png"
    canvas.save(image_output)

    metadata = {
        "image": filename,
        "surface": args.surface,
        "model": model.__class__.__name__,
        "device": str(device),
        "model_forward_latency_ms": latency,
        "surface_mask_iou": metrics["iou"],
        "surface_mask_dice": metrics["dice"],
        "target_surface_pixels": metrics["target_pixels"],
        "predicted_surface_pixels": metrics["prediction_pixels"],
        "corners_source": "ground-truth surface mask minimum-area rectangle",
        "corners": corners.tolist(),
        "texture": "synthetic procedural ceramic tile; pipeline test only",
        "prediction_render_status": prediction_status,
        "comparison_method": (
            "Same image, corners, texture and blending settings; only the surface mask changes."
        ),
        "output_image": str(image_output),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
