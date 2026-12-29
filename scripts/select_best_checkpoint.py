"""Select and copy the validation-best checkpoint."""

import argparse
import json
from pathlib import Path

from surface_intelligence.evaluation.checkpoint_selection import select_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    print(json.dumps(select_checkpoint(Path(args.results)), indent=2))


if __name__ == "__main__":
    main()
