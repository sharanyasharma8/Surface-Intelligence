"""Predict a surface mask and project a material texture onto it."""

import argparse
import json

import numpy as np
from PIL import Image

from surface_intelligence.geometry.surface import estimate_quadrilateral
from surface_intelligence.inference.predictor import load_checkpoint, predict_image
from surface_intelligence.rendering.material import render_material


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--texture", required=True)
    parser.add_argument("--surface", choices=("wall", "floor"), default="floor")
    parser.add_argument("--corners", help="JSON array of four [x, y] points")
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--rotation", type=float, default=0.0)
    parser.add_argument("--output", default="material-result.png")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    texture = Image.open(args.texture).convert("RGB")
    model, config, device = load_checkpoint(args.checkpoint)
    predicted, latency = predict_image(
        model, image, device, int(config["training"]["image_size"])
    )
    mask = (predicted == (2 if args.surface == "floor" else 1)).astype(np.uint8)

    if args.corners:
        corners = np.asarray(json.loads(args.corners), dtype=np.float32)
    else:
        estimate = estimate_quadrilateral(mask)
        corners = estimate["corners"]
        print(
            "Geometry heuristic:", estimate["confidence_heuristic"],
            "Inspect the estimated quadrilateral before rendering."
        )

    result = render_material(
        np.asarray(image), mask, np.asarray(texture), corners,
        tile_size=args.tile_size, texture_rotation=args.rotation
    )
    Image.fromarray(result).save(args.output)
    print(f"Saved {args.output}; model forward pass: {latency:.2f} ms")


if __name__ == "__main__":
    main()
