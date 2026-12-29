"""Download the public wall/floor instance-segmentation dataset."""

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="wallpart1")
    parser.add_argument("--project", default="wall-floor-pli4x")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--output", default="data/wall-floor")
    args = parser.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        parser.error(
            "ROBOFLOW_API_KEY is not set. Create a Roboflow API key and export it "
            "in your shell; the key is never stored by this script."
        )

    try:
        from roboflow import Roboflow
    except ImportError as error:
        raise SystemExit(
            'Roboflow is optional. Install it with: pip install -e ".[roboflow]"'
        ) from error

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    client = Roboflow(api_key=api_key)
    project = client.workspace(args.workspace).project(args.project)
    version = project.version(args.version)
    dataset = version.download("coco", location=str(output))
    location = Path(getattr(dataset, "location", output))

    missing = [
        split for split in ("train", "valid", "test")
        if not (location / split / "_annotations.coco.json").is_file()
    ]
    if missing:
        raise SystemExit(
            f"Download completed at {location}, but expected COCO annotation files "
            f"were not found for splits: {', '.join(missing)}. Inspect the export layout "
            "and update configs/experiment.yaml before training."
        )
    print(f"Dataset downloaded to {location}")


if __name__ == "__main__":
    main()
