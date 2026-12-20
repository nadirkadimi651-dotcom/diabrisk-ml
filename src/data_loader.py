import argparse
from pathlib import Path

import pandas as pd

from src.config import (
    CDC_CLEAN_PATH,
    CDC_RAW_DIR,
    CDC_RAW_FILE_BINARY,
    CDC_RAW_FILE_LEGACY,
    CLINICAL_CLEAN_PATH,
    CLINICAL_RAW_DIR,
    CLINICAL_RAW_FILE,
    PROCESSED_DIR,
)


def _raw_path(directory: Path, filename: str, label: str) -> Path:
    path = directory / filename
    if not path.exists():
        raise FileNotFoundError(f"[{label}] Fichier introuvable : {path}")
    return path


def load_and_clean_cdc(strict_dedup: bool = False) -> pd.DataFrame:
    """Charge BRFSS 2015 et construit la cible binaire.

    Cible : Diabetes_binary = 1 uniquement pour le diabète (Diabetes_012 == 2).
    Le prédiabète (Diabetes_012 == 1, 4 631 personnes) est classé avec les négatifs.

    strict_dedup=False (défaut, "legacy") : reproduit exactement le jeu du rapport
        (229 781 lignes). On lit le fichier 012 et on dédoublonne AVANT de binariser :
        deux personnes identiques, l'une prédiabétique, l'autre non, deviennent
        deux lignes identiques une fois la cible binarisée -> 307 doublons résiduels.
    strict_dedup=True : lit le fichier binaire et dédoublonne directement
        (229 474 lignes, 0 doublon). À utiliser pour une v2 propre ; il faut alors
        réentraîner les modèles et régénérer les explainers SHAP.
    """
    if strict_dedup:
        csv_path = _raw_path(CDC_RAW_DIR, CDC_RAW_FILE_BINARY, "CDC")
        print(f"[CDC] Lecture de {csv_path.name} (dédoublonnage strict)...")
        df = pd.read_csv(csv_path).drop_duplicates().dropna(how="all")
        df["Diabetes_binary"] = df["Diabetes_binary"].astype(int)
        return df

    csv_path = _raw_path(CDC_RAW_DIR, CDC_RAW_FILE_LEGACY, "CDC")
    print(f"[CDC] Lecture de {csv_path.name} (mode legacy, identique au rapport)...")
    df = pd.read_csv(csv_path).drop_duplicates().dropna(how="all")
    df["Diabetes_binary"] = (pd.to_numeric(df["Diabetes_012"], errors="coerce").fillna(0) == 2).astype(int)
    return df.drop(columns=["Diabetes_012"])


def load_and_clean_clinical() -> pd.DataFrame:
    csv_path = _raw_path(CLINICAL_RAW_DIR, CLINICAL_RAW_FILE, "CLINICAL")
    print(f"[CLINICAL] Lecture de {csv_path.name}...")
    df = pd.read_csv(csv_path).drop_duplicates().dropna(how="all")
    df["diabetes"] = (pd.to_numeric(df["diabetes"], errors="coerce").fillna(0) > 0).astype(int)
    return df


def run_data_loader(strict_dedup: bool = False, write: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    cdc_df = load_and_clean_cdc(strict_dedup=strict_dedup)
    clinical_df = load_and_clean_clinical()

    print(f"[CDC] {cdc_df.shape[0]} lignes, {cdc_df.shape[1]} colonnes, "
          f"{int(cdc_df.duplicated().sum())} doublons résiduels, prévalence {cdc_df['Diabetes_binary'].mean():.4f}")
    print(f"[CLINICAL] {clinical_df.shape[0]} lignes, {clinical_df.shape[1]} colonnes, "
          f"{int(clinical_df.duplicated().sum())} doublons résiduels, prévalence {clinical_df['diabetes'].mean():.4f}")

    if write:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        cdc_df.to_parquet(CDC_CLEAN_PATH, index=False)
        clinical_df.to_parquet(CLINICAL_CLEAN_PATH, index=False)
        print(f"[DATA] Sauvegardé dans {PROCESSED_DIR}")
    return cdc_df, clinical_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Préparation des données DiabRisk")
    parser.add_argument("--strict-dedup", action="store_true", help="Dédoublonnage après binarisation (v2, 229 474 lignes)")
    parser.add_argument("--dry-run", action="store_true", help="Ne pas écrire les .parquet")
    args = parser.parse_args()
    run_data_loader(strict_dedup=args.strict_dedup, write=not args.dry_run)
