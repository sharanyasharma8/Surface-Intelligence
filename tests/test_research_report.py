import json

import pytest

from surface_intelligence.evaluation.report import build_report


def test_report_requires_all_six_runs(tmp_path):
    matrix = tmp_path / "experiment-matrix"
    matrix.mkdir()
    (matrix / "summary.json").write_text(
        json.dumps([{"model": "unet", "augmentation": "baseline"}]),
        encoding="utf-8",
    )
    (tmp_path / "run-config.json").write_text(
        json.dumps({"config": {}, "run": {}}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Missing experiment rows"):
        build_report(tmp_path)
