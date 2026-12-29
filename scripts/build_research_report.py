"""Write the research report for a completed six-run matrix."""

import argparse
from pathlib import Path

from surface_intelligence.evaluation.report import build_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    results_dir = Path(args.results)
    output = Path(args.output) if args.output else results_dir / "RESEARCH_REPORT.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_report(results_dir), encoding="utf-8")
    print(f"Research report written to {output}")


if __name__ == "__main__":
    main()
