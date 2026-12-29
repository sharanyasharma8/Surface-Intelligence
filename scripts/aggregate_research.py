"""Aggregate repeated-seed validation outputs."""

import argparse
import json
from pathlib import Path

from surface_intelligence.evaluation.repeated_seed import aggregate_repeated_seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[21, 42, 84])
    parser.add_argument("--iterations", type=int, default=10000)
    args = parser.parse_args()
    if args.iterations < 100:
        raise ValueError("At least 100 bootstrap iterations are required")
    result = aggregate_repeated_seeds(
        Path(args.results), args.seeds, args.iterations
    )
    print(json.dumps({
        "seeds": result["seeds"],
        "full_heldout_image_count": result["full_heldout_image_count"],
        "summary": str(Path(args.results) / "aggregate" / "repeated-seed-summary.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
