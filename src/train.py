"""Entraînement des deux pipelines DiabRisk (CDC grand public / Clinique).

Par défaut, le script entraîne et évalue SANS écraser les modèles .joblib : les
explainers SHAP sérialisés dépendent des pipelines livrés, et le rapport cite leurs
performances exactes. Utiliser --save uniquement pour produire une nouvelle version.
"""
import argparse
import json

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    BENCHMARK_RESULTS_PATH,
    CDC_CLEAN_PATH,
    CDC_MODEL_PATH,
    CDC_TARGET,
    CLINICAL_CLEAN_PATH,
    CLINICAL_MODEL_PATH,
    CLINICAL_TARGET,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.preprocess import build_preprocessor, split_features_target


def make_split(df: pd.DataFrame, target_col: str):
    """Partition 80/20 stratifiée, random_state=42 (protocole du rapport, section 2.5)."""
    X, y = split_features_target(df, target_col)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def _train_single_pipeline(df: pd.DataFrame, target_col: str, model_name: str = "hgb") -> tuple[Pipeline, dict]:
    X_train, X_test, y_train, y_test = make_split(df, target_col)

    estimator = (
        HistGradientBoostingClassifier(random_state=RANDOM_STATE)
        if model_name == "hgb"
        else LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    )
    pipe = Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", estimator)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": list(X_train.columns),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "recall_seuil_0.5": float(recall_score(y_test, y_pred, zero_division=0)),
        "precision_seuil_0.5": float(precision_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
    }
    return pipe, metrics


def run_training(save: bool = False) -> dict:
    cdc_df = pd.read_parquet(CDC_CLEAN_PATH)
    clinical_df = pd.read_parquet(CLINICAL_CLEAN_PATH)

    print("[TRAIN] Entraînement du pipeline CDC...")
    cdc_pipe, cdc_metrics = _train_single_pipeline(cdc_df, CDC_TARGET)
    print("[TRAIN] Entraînement du pipeline Clinical...")
    clinical_pipe, clinical_metrics = _train_single_pipeline(clinical_df, CLINICAL_TARGET)

    results = {"cdc": cdc_metrics, "clinical": clinical_metrics}
    for name, m in results.items():
        print(f"[TRAIN] {name}: ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
              f"rappel@0.5={m['recall_seuil_0.5']:.4f}  accuracy={m['accuracy']:.4f}")

    if save:
        joblib.dump(cdc_pipe, CDC_MODEL_PATH)
        joblib.dump(clinical_pipe, CLINICAL_MODEL_PATH)
        BENCHMARK_RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[TRAIN] Modèles et métriques écrits dans {MODELS_DIR}")
        print("[TRAIN] ATTENTION : régénérer aussi les explainers SHAP (src/explain.py) avec ces nouveaux modèles.")
    else:
        print("[TRAIN] Mode lecture seule : aucun fichier modifié (utiliser --save pour écrire les modèles).")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement DiabRisk")
    parser.add_argument("--save", action="store_true", help="Écrire les .joblib et benchmark_results.json")
    run_training(save=parser.parse_args().save)
