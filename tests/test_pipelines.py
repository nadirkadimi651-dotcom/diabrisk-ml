"""Tests des pipelines DiabRisk. Lancer depuis la racine : `python -m pytest -q`
ou, sans pytest : `python tests/test_pipelines.py`."""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix

from src.benchmark import DATASETS
from src.config import CDC_CLEAN_PATH, CLINICAL_CLEAN_PATH
from src.train import make_split


needs_data = pytest.mark.skipif(not (CDC_CLEAN_PATH.exists() and CLINICAL_CLEAN_PATH.exists()),
                                reason="data/processed/*.parquet absent du dépôt")

# Seuils recommandés et matrices de confusion du Tableau 8 du rapport (jeu de test).
REPORT = {
    "cdc": {"threshold": 0.1421, "tn": 26337, "fp": 12600, "fn": 1339, "tp": 5681, "n_rows": 229781},
    "clinical": {"threshold": 0.2197, "tn": 16987, "fp": 547, "fn": 341, "tp": 1355, "n_rows": 96146},
}


@needs_data
@pytest.mark.parametrize("dataset", list(DATASETS))
def test_pipeline_predicts(dataset):
    """Le pipeline se charge et renvoie des probabilités de forme (n, 2) comprises entre 0 et 1."""
    clean_path, target, model_path = DATASETS[dataset]
    assert clean_path.exists(), f"[{dataset}] Fichier manquant : {clean_path}"
    assert model_path.exists(), f"[{dataset}] Modèle manquant : {model_path}"
    df = pd.read_parquet(clean_path)
    sample = df.drop(columns=[target]).head(5)
    proba = joblib.load(model_path).predict_proba(sample)
    assert proba.shape == (len(sample), 2)
    assert np.all((proba >= 0) & (proba <= 1))


@needs_data
@pytest.mark.parametrize("dataset", list(DATASETS))
def test_report_table8_is_reproduced(dataset):
    """Garde-fou : le modèle livré redonne EXACTEMENT les matrices de confusion du rapport."""
    clean_path, target, model_path = DATASETS[dataset]
    ref = REPORT[dataset]
    df = pd.read_parquet(clean_path)
    assert len(df) == ref["n_rows"], "Le jeu de données a changé : les chiffres du rapport ne sont plus valides"
    _, X_test, _, y_test = make_split(df, target)
    proba = joblib.load(model_path).predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, (proba >= ref["threshold"]).astype(int)).ravel()
    assert (tn, fp, fn, tp) == (ref["tn"], ref["fp"], ref["fn"], ref["tp"])


@needs_data
def test_feature_names_match_between_data_and_model():
    """Les colonnes attendues par le pipeline sont bien celles du fichier nettoyé."""
    for dataset, (clean_path, target, model_path) in DATASETS.items():
        cols = [c for c in pd.read_parquet(clean_path).columns if c != target]
        model_cols = list(joblib.load(model_path).feature_names_in_)
        assert cols == model_cols, f"[{dataset}] colonnes différentes : {set(cols) ^ set(model_cols)}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
