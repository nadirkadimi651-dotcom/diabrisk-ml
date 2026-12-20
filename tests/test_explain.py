"""Tests de src/explain.py et de models/benchmark_results.json (Maroua)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import CDC_CLEAN_PATH, CLINICAL_CLEAN_PATH  # noqa: E402
from src.explain import MODES, load_explainer  # noqa: E402

needs_data = pytest.mark.skipif(not (CDC_CLEAN_PATH.exists() and CLINICAL_CLEAN_PATH.exists()),
                                reason="data/processed/*.parquet absent du dépôt")


@needs_data
@pytest.mark.parametrize("mode", list(MODES))
def test_additivity_and_output_shape(mode):
    cfg = MODES[mode]
    df = pd.read_parquet(cfg["data"])
    row = df.drop(columns=cfg["target"]).sample(1, random_state=0)
    exp = load_explainer(cfg["explainer"])
    proba, contribs = exp.explain_one(row)
    assert 0.0 <= proba <= 1.0
    assert set(contribs.columns) == {"feature", "label", "value", "shap"}
    assert len(contribs) == len(exp.columns)
    assert abs(exp.base_value + contribs["shap"].sum() - proba) < 1e-6
    assert contribs["shap"].abs().is_monotonic_decreasing


@pytest.mark.parametrize("mode", list(MODES))
def test_benchmark_json(mode):
    j = json.load(open(ROOT / "models" / "benchmark_results.json"))[mode]
    for k in ["n_train", "n_test", "features", "accuracy", "f1", "roc_auc", "recall", "pr_auc", "recommended_threshold"]:
        assert k in j
    thr = j["recommended_threshold"]["value"]
    assert 0 < thr < 1
    assert j["recommended_threshold"]["metrics_test"]["recall"] >= 0.75
