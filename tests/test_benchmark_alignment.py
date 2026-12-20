"""Garde-fous du benchmark : les 6 configurations de src/benchmark.py redonnent EXACTEMENT les
Tableaux 5 et 6 du rapport (models/benchmark_results.json), et le JSON contient les nouvelles sections.
Durée : environ 1 minute (entraîne 12 modèles)."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.benchmark import DATASETS, MODEL_LABELS, make_pipeline
from src.config import BENCHMARK_RESULTS_PATH, CDC_CLEAN_PATH, CLINICAL_CLEAN_PATH
from src.train import make_split


needs_data = pytest.mark.skipif(not (CDC_CLEAN_PATH.exists() and CLINICAL_CLEAN_PATH.exists()),
                                reason="data/processed/*.parquet absent du dépôt")


@pytest.fixture(scope="module")
def results():
    return json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))


@needs_data
@pytest.mark.parametrize("dataset", list(DATASETS))
@pytest.mark.parametrize("key", list(MODEL_LABELS))
def test_model_matches_report_tables(dataset, key, results):
    path, target, _ = DATASETS[dataset]
    X_train, X_test, y_train, y_test = make_split(pd.read_parquet(path), target)
    proba = make_pipeline(key, X_train, y_train).fit(X_train, y_train).predict_proba(X_test)[:, 1]
    ref = results[dataset]["model_comparison"][MODEL_LABELS[key]]
    assert roc_auc_score(y_test, proba) == pytest.approx(ref["roc_auc"], abs=1e-6)
    assert average_precision_score(y_test, proba) == pytest.approx(ref["pr_auc"], abs=1e-6)


@pytest.mark.parametrize("dataset", list(DATASETS))
def test_json_has_cv_ci_and_baseline(dataset, results):
    j = results[dataset]
    assert set(j["cross_validation_5fold"]) == set(MODEL_LABELS.values())
    ci = j["bootstrap_ci95"]
    assert ci["n_resamples"] == 1000
    assert ci["rappel"]["ic95_bas"] < ci["rappel"]["valeur"] < ci["rappel"]["ic95_haut"]
    assert 0 < j["baseline_rule_age45_bmi25"]["taux_alerte"] < 1
