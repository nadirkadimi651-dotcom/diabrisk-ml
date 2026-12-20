"""Benchmark rigoureux DiabRisk : validation croisée, seuils out-of-fold, IC bootstrap, baseline.

Tout est calculé sur le jeu d'ENTRAÎNEMENT (CV stratifiée à 5 plis) pour comparer et régler
les seuils ; le jeu de test n'est utilisé que pour l'évaluation finale du modèle retenu.

Usage (depuis la racine du dépôt) :
    python -m src.benchmark cv --dataset cdc            # comparaison des 6 modèles par CV
    python -m src.benchmark cv --dataset clinical --models lr hgb
    python -m src.benchmark final                       # seuils OOF + test + IC bootstrap + baseline
Les résultats sont fusionnés dans models/cv_benchmark_results.json.
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    CDC_CLEAN_PATH,
    CDC_MODEL_PATH,
    CDC_TARGET,
    CLINICAL_CLEAN_PATH,
    CLINICAL_MODEL_PATH,
    CLINICAL_TARGET,
    CV_RESULTS_PATH,
    N_BOOTSTRAP,
    N_SPLITS,
    RANDOM_STATE,
    TARGET_RECALL,
)
from src.preprocess import build_preprocessor
from src.train import make_split

DATASETS = {
    "cdc": (CDC_CLEAN_PATH, CDC_TARGET, CDC_MODEL_PATH),
    "clinical": (CLINICAL_CLEAN_PATH, CLINICAL_TARGET, CLINICAL_MODEL_PATH),
}

MODEL_LABELS = {
    "lr": "Régression logistique (balanced)",
    "rf": "Random Forest (balanced)",
    "hgb": "HistGradientBoosting (défaut)",
    "hgb_bal": "HistGradientBoosting (balanced)",
    "xgb": "XGBoost (scale_pos_weight)",
    "lgbm": "LightGBM (scale_pos_weight)",
}


def build_estimator(key: str, y_train: pd.Series):
    """Les 6 configurations du rapport, avec les hyperparamètres EXACTS du notebook 03 (Maroua).

    scale_pos_weight = n_neg / n_pos du jeu d'entraînement. Vérifié : ces réglages redonnent
    à 1e-4 près les Tableaux 5 et 6 du rapport (voir tests/test_benchmark_alignment.py).
    """
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    if key == "lr":
        return LogisticRegression(max_iter=2000, class_weight="balanced")
    if key == "rf":
        return RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=5,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE)
    if key == "hgb":
        return HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    if key == "hgb_bal":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    if key == "xgb":
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=spw, tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE,
                             eval_metric="logloss")
    if key == "lgbm":
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                              scale_pos_weight=spw, random_state=RANDOM_STATE, verbose=-1)
    raise ValueError(key)


def make_pipeline(key: str, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", build_estimator(key, y_train))])


def _load(dataset: str):
    path, target, model_path = DATASETS[dataset]
    df = pd.read_parquet(path)
    X_train, X_test, y_train, y_test = make_split(df, target)
    return X_train, X_test, y_train, y_test, model_path


def _merge_results(section: str, dataset: str, payload: dict) -> None:
    data = json.loads(CV_RESULTS_PATH.read_text(encoding="utf-8")) if CV_RESULTS_PATH.exists() else {}
    data.setdefault(dataset, {}).setdefault(section, {}).update(payload)
    CV_RESULTS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- CV
def run_cv(dataset: str, models: list[str]) -> None:
    X_train, _, y_train, _, _ = _load(dataset)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "recall": "recall", "precision": "precision"}
    for key in models:
        t0 = time.time()
        res = cross_validate(make_pipeline(key, X_train, y_train), X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        row = {m: {"mean": float(np.mean(res[f"test_{m}"])), "std": float(np.std(res[f"test_{m}"], ddof=1))}
               for m in scoring}
        row["label"] = MODEL_LABELS[key]
        _merge_results("cv", dataset, {key: row})
        print(f"[CV:{dataset}] {MODEL_LABELS[key]:<36} ROC-AUC {row['roc_auc']['mean']:.4f}±{row['roc_auc']['std']:.4f}  "
              f"PR-AUC {row['pr_auc']['mean']:.4f}±{row['pr_auc']['std']:.4f}  "
              f"rappel@défaut {row['recall']['mean']:.3f}  ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- seuils
def threshold_for_recall(y_true, proba, target: float = TARGET_RECALL) -> float:
    """Plus grand seuil dont le rappel (sur les prédictions OOF) reste >= target."""
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = np.where(recall[:-1] >= target)[0]
    return float(thresholds[ok.max()])


def oof_proba(pipe: Pipeline, X_train, y_train) -> np.ndarray:
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]


# --------------------------------------------------------------------------- IC bootstrap
def _rates(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else float("nan")
    return {"rappel": div(tp, tp + fn), "precision": div(tp, tp + fp), "specificite": div(tn, tn + fp),
            "vpn": div(tn, tn + fn), "taux_alerte": (tp + fp) / len(y)}


def bootstrap_ci(y, proba, threshold: float, n_boot: int = N_BOOTSTRAP, seed: int = RANDOM_STATE) -> dict:
    """IC 95 % par bootstrap percentile (rééchantillonnage des observations du jeu de test)."""
    y = np.asarray(y); proba = np.asarray(proba)
    rng = np.random.default_rng(seed)
    point = _rates(y, (proba >= threshold).astype(int))
    point["roc_auc"] = float(roc_auc_score(y, proba)); point["pr_auc"] = float(average_precision_score(y, proba))
    draws = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, pb = y[idx], proba[idx]
        r = _rates(yb, (pb >= threshold).astype(int))
        r["roc_auc"] = roc_auc_score(yb, pb); r["pr_auc"] = average_precision_score(yb, pb)
        for k, v in r.items():
            draws[k].append(v)
    return {k: {"valeur": float(point[k]), "ic95_bas": float(np.nanpercentile(draws[k], 2.5)),
                "ic95_haut": float(np.nanpercentile(draws[k], 97.5))} for k in point}


# --------------------------------------------------------------------------- baseline
def baseline_rule(dataset: str, X: pd.DataFrame) -> np.ndarray:
    """Règle clinique simple : âge >= 45 ans ET IMC >= 25 (équivalent de la grille de dépistage de base).

    CDC : Age est codé par tranches (6 = 45-49 ans), CLINIQUE : âge en années.
    """
    if dataset == "cdc":
        return ((X["Age"] >= 6) & (X["BMI"] >= 25)).astype(int).to_numpy()
    return ((X["age"] >= 45) & (X["bmi"] >= 25)).astype(int).to_numpy()


def precision_at_recall(y, proba, target_recall: float) -> tuple[float, float]:
    """Précision et taux d'alerte du modèle quand on règle son seuil pour égaler un rappel donné.

    Le seuil est cherché sur une grille de 2 001 quantiles des probabilités prédites (le plus élevé qui
    atteint au moins le rappel cible).
    """
    y = np.asarray(y)
    best = None
    for t in np.quantile(proba, np.linspace(0, 1, 2001)):
        r = _rates(y, (proba >= t).astype(int))
        if r["rappel"] >= target_recall and (best is None or t > best[0]):
            best = (t, r)
    return best[1]["precision"], best[1]["taux_alerte"]


# --------------------------------------------------------------------------- évaluation finale
def run_final(dataset: str) -> None:
    X_train, X_test, y_train, y_test, model_path = _load(dataset)

    # 1) seuil recall80 réglé sur les prédictions OOF (le test n'intervient pas)
    pipe = make_pipeline("hgb", X_train, y_train)
    proba_oof = oof_proba(pipe, X_train, y_train)
    thr = threshold_for_recall(y_train, proba_oof)
    print(f"[FINAL:{dataset}] seuil recall80 (OOF {N_SPLITS} plis) = {thr:.4f}")

    # 2) évaluation sur le test avec le modèle LIVRÉ (.joblib) + IC bootstrap
    model = joblib.load(model_path)
    proba_test = model.predict_proba(X_test)[:, 1]
    ci = bootstrap_ci(y_test, proba_test, thr)
    for k, v in ci.items():
        print(f"   {k:<12} {v['valeur']:.4f}  IC95 [{v['ic95_bas']:.4f} ; {v['ic95_haut']:.4f}]")

    # 3) baseline règle simple vs modèle à rappel égal
    base_pred = baseline_rule(dataset, X_test)
    base = _rates(np.asarray(y_test), base_pred)
    p_model, alert_model = precision_at_recall(y_test, proba_test, base["rappel"])
    print(f"   baseline (âge>=45 & IMC>=25) : rappel {base['rappel']:.3f}, précision {base['precision']:.3f}, "
          f"alerte {base['taux_alerte']:.3f}")
    print(f"   modèle au même rappel        : précision {p_model:.3f}, alerte {alert_model:.3f}")

    _merge_results("final", dataset, {
        "seuil_recall80_oof": thr, "bootstrap": {"n": N_BOOTSTRAP, "methode": "percentile, rééchantillonnage du test"},
        "metriques_test": ci,
        "baseline_age45_imc25": {**base, "precision_modele_a_rappel_egal": p_model, "taux_alerte_modele_a_rappel_egal": alert_model},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark DiabRisk")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_cv = sub.add_parser("cv"); p_cv.add_argument("--dataset", choices=DATASETS, required=True)
    p_cv.add_argument("--models", nargs="+", default=list(MODEL_LABELS), choices=list(MODEL_LABELS))
    p_final = sub.add_parser("final"); p_final.add_argument("--dataset", choices=DATASETS, default=None)
    args = parser.parse_args()
    if args.cmd == "cv":
        run_cv(args.dataset, args.models)
    else:
        for ds in ([args.dataset] if args.dataset else list(DATASETS)):
            run_final(ds)
