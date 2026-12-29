import numpy as np
import pytest

from surface_intelligence.evaluation.evaluation_config import evaluation_config
from surface_intelligence.evaluation.repeated_seed import hierarchical_bootstrap


def test_evaluation_config_uses_checkpoint_settings_without_mutating_input():
    config = {
        "training": {"image_size": 512, "batch_size": 8, "workers": 4, "epochs": 30},
        "data": {"format": "ade20k"},
    }
    checkpoint = {
        "training": {"image_size": 96, "batch_size": 4, "workers": 2, "epochs": 2}
    }

    result = evaluation_config(config, checkpoint)

    assert result["training"]["image_size"] == 96
    assert result["training"]["batch_size"] == 4
    assert result["training"]["workers"] == 2
    assert result["training"]["epochs"] == 2
    assert config["training"]["image_size"] == 512


def test_hierarchical_bootstrap_has_expected_counts_and_interval():
    values = np.array([[0.1, 0.2, 0.3], [0.2, 0.3, 0.4], [0.3, 0.4, 0.5]])
    result = hierarchical_bootstrap(values, np.random.default_rng(4), 1000)

    assert result["mean"] == pytest.approx(0.3)
    assert len(result["ci95"]) == 2
    assert result["seed_count"] == 3
    assert result["image_count"] == 3
