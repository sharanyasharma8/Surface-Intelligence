"""Select a checkpoint using only the model-selection validation score."""

import json
import shutil
from pathlib import Path


def select_checkpoint(results_dir: Path) -> dict:
    summary_path = results_dir / "experiment-matrix" / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Experiment summary is missing: {summary_path}")
    with summary_path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not rows:
        raise ValueError("Experiment summary contains no runs")

    selected = max(
        rows,
        key=lambda row: row["best_validation_foreground_macro_iou"],
    )
    source = Path(selected["checkpoint"])
    if not source.is_file():
        raise FileNotFoundError(f"Selected checkpoint does not exist: {source}")

    output_dir = results_dir / "selected-checkpoint"
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "best.pt"
    shutil.copy2(source, destination)
    metadata = {
        "model": selected["model"],
        "augmentation": selected["augmentation"],
        "validation_foreground_macro_iou": selected[
            "best_validation_foreground_macro_iou"
        ],
        "selection_metric": "validation foreground macro IoU",
        "source_checkpoint": str(source),
        "selected_checkpoint": str(destination),
    }
    with (output_dir / "selection.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return metadata
