"""Export a deterministic held-out ADE20K sample for manual condition tagging."""

import argparse
from pathlib import Path

import yaml

from surface_intelligence.data.factory import create_evaluation_dataset
from surface_intelligence.data.sampling import sample_subset
from surface_intelligence.evaluation.condition_review import write_condition_review


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--output", default="results/condition-review")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config["data"].get("format") != "ade20k":
        raise SystemExit("Condition review export currently supports ADE20K only.")

    seed = int(config["training"]["seed"]) + 3000
    dataset = create_evaluation_dataset(config, "test")
    selected = sample_subset(dataset, args.limit, seed)
    samples = [
        (image_path, relative_name)
        for image_path, _, relative_name in selected.samples
    ]
    pages = write_condition_review(samples, args.output)

    print(f"Exported {len(samples)} images to {len(pages)} contact sheets.")
    print(f"Complete the condition tags in {Path(args.output) / 'condition_tags.csv'}.")


if __name__ == "__main__":
    main()
