"""Explicabilité SHAP pour DiabRisk (Maroua El Hassani).

Les modèles finaux sont des Pipelines sklearn (HistGradientBoosting), non supportés
par shap.TreeExplainer. On utilise donc un explainer *Permutation* agnostique au
modèle, appliqué sur les variables BRUTES (celles que l'utilisateur saisit dans
l'app), ce qui évite d'avoir à "défaire" le one-hot de la version clinique.

Usage (app Streamlit) :
    from src.explain import load_explainer
    exp = load_explainer("models/cdc_shap_explainer.joblib")
    risk, contribs = exp.explain_one(row_df)     # contribs : DataFrame trié
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
# .joblib à la racine du dépôt (Streamlit Cloud) ou dans models/
MODELS_DIR = ROOT / "models" if (ROOT / "models" / "cdc_screening_pipeline.joblib").exists() else ROOT


def _processed(name: str) -> Path:
    """Fichier .parquet nettoyé, que le dossier s'appelle `Data/` ou `data/` (Windows ignore la casse, Linux non)."""
    for top in ("Data", "data"):
        candidate = ROOT / top / "processed" / name
        if candidate.exists():
            return candidate
    return ROOT / "data" / "processed" / name

MODES = {
    "cdc": {
        "pipeline": MODELS_DIR / "cdc_screening_pipeline.joblib",
        "explainer": MODELS_DIR / "cdc_shap_explainer.joblib",
        "data": _processed("cdc_clean.parquet"),
        "target": "Diabetes_binary",
    },
    "clinical": {
        "pipeline": MODELS_DIR / "clinical_pipeline.joblib",
        "explainer": MODELS_DIR / "clinical_shap_explainer.joblib",
        "data": _processed("clinical_clean.parquet"),
        "target": "diabetes",
    },
}

# Libellés lisibles (FR) pour l'interface
LABELS_FR = {
    "HighBP": "Hypertension", "HighChol": "Cholestérol élevé", "CholCheck": "Contrôle du cholestérol (5 ans)",
    "BMI": "IMC", "Smoker": "Fumeur (≥100 cigarettes)", "Stroke": "Antécédent d'AVC",
    "HeartDiseaseorAttack": "Maladie coronarienne / infarctus", "PhysActivity": "Activité physique (30 j)",
    "Fruits": "Consomme des fruits", "Veggies": "Consomme des légumes",
    "HvyAlcoholConsump": "Forte consommation d'alcool", "AnyHealthcare": "Couverture santé",
    "NoDocbcCost": "Renoncement aux soins (coût)", "GenHlth": "Santé générale perçue",
    "MentHlth": "Jours de mauvaise santé mentale", "PhysHlth": "Jours de mauvaise santé physique",
    "DiffWalk": "Difficulté à marcher", "Sex": "Sexe", "Age": "Tranche d'âge",
    "Education": "Niveau d'éducation", "Income": "Revenu",
    "gender": "Sexe", "age": "Âge", "hypertension": "Hypertension", "heart_disease": "Maladie cardiaque",
    "smoking_history": "Tabagisme", "bmi": "IMC", "HbA1c_level": "HbA1c (%)",
    "blood_glucose_level": "Glycémie (mg/dL)",
}


class PipelineExplainer:
    """Wrapper picklable : Pipeline sklearn + SHAP Permutation sur variables brutes."""

    def __init__(self, pipeline, background: pd.DataFrame, max_evals_factor: int = 2):
        self.pipeline = pipeline
        self.columns = list(background.columns)
        background = background.reset_index(drop=True)
        # variables texte -> codes entiers (SHAP masque des tableaux numériques)
        self.cat_cols = [c for c in self.columns if not pd.api.types.is_numeric_dtype(background[c])]
        self.categories = {c: sorted(background[c].astype(str).unique()) for c in self.cat_cols}
        self.background = background
        self._bg_enc = self._encode(background)
        self.base_value = float(self._predict(self._bg_enc).mean())
        self.max_evals = max_evals_factor * (2 * len(self.columns) + 1)

    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns].copy()
        for c in self.cat_cols:
            X[c] = X[c].astype(str).map({v: i for i, v in enumerate(self.categories[c])}).astype(float)
        return X.values.astype(float)

    def _predict(self, arr: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(arr, columns=self.columns)
        for c in self.cat_cols:
            idx = df[c].round().astype(int).clip(0, len(self.categories[c]) - 1)
            df[c] = np.array(self.categories[c], dtype=object)[idx.values]
        return self.pipeline.predict_proba(df)[:, 1]

    def _explainer(self):
        masker = shap.maskers.Independent(self._bg_enc, max_samples=len(self._bg_enc))
        return shap.PermutationExplainer(self._predict, masker, seed=42)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Contributions SHAP (en probabilité) pour chaque ligne de X."""
        X = X[self.columns]
        ex = self._explainer()
        return ex(self._encode(X), max_evals=self.max_evals, silent=True).values

    def explain_one(self, row: pd.DataFrame, top_k: int | None = None):
        """Retourne (proba, DataFrame[feature, label, value, shap]) trié par |shap|."""
        row = row[self.columns].iloc[[0]]
        proba = float(self.pipeline.predict_proba(row)[0, 1])
        sv = self.shap_values(row)[0]
        out = pd.DataFrame({
            "feature": self.columns,
            "label": [LABELS_FR.get(c, c) for c in self.columns],
            "value": row.iloc[0].values,
            "shap": sv,
        })
        out = out.reindex(out["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        return proba, (out.head(top_k) if top_k else out)


def build_explainer(mode: str, n_background: int = 100, seed: int = 42) -> PipelineExplainer:
    cfg = MODES[mode]
    df = pd.read_parquet(cfg["data"])
    X = df.drop(columns=cfg["target"])
    bg = X.sample(n_background, random_state=seed)
    return PipelineExplainer(joblib.load(cfg["pipeline"]), bg)


def save_explainer(mode: str, **kw) -> Path:
    exp = build_explainer(mode, **kw)
    joblib.dump(exp, MODES[mode]["explainer"])
    return MODES[mode]["explainer"]


def load_explainer(path) -> PipelineExplainer:
    return joblib.load(path)


def global_importance(mode: str, n_samples: int = 400, seed: int = 42) -> pd.DataFrame:
    """Importance globale = moyenne des |SHAP| sur un échantillon aléatoire du jeu nettoyé (pas du seul jeu de test)."""
    cfg = MODES[mode]
    df = pd.read_parquet(cfg["data"])
    X = df.drop(columns=cfg["target"]).sample(n_samples, random_state=seed)
    exp = joblib.load(cfg["explainer"]) if cfg["explainer"].exists() else build_explainer(mode)
    sv = exp.shap_values(X)
    imp = pd.DataFrame({"feature": exp.columns, "mean_abs_shap": np.abs(sv).mean(0)})
    return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    for m in MODES:
        print("saved:", save_explainer(m))
