from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_dir(*parts: str) -> Path:
    """Trouve un dossier quelle que soit la casse (Data/ ou data/).

    Windows ignore la casse, Linux (Streamlit Cloud, CI) non : on teste les deux
    variantes pour que le code fonctionne partout.
    """
    for top in ("Data", "data"):
        candidate = BASE_DIR.joinpath(top, *parts)
        if candidate.exists():
            return candidate
    return BASE_DIR.joinpath("data", *parts)


CDC_RAW_DIR = next(
    (d for d in (_resolve_dir("raw", "CDC"), _resolve_dir("raw", "cdc")) if d.exists()),
    _resolve_dir("raw", "CDC"),
)
CLINICAL_RAW_DIR = _resolve_dir("raw", "clinical")

PROCESSED_DIR = _resolve_dir("processed")
# Les .joblib sont à la RACINE du dépôt (exigé par Streamlit Cloud / components.py) ; on accepte aussi models/.
MODELS_DIR = BASE_DIR / "models" if (BASE_DIR / "models" / "cdc_screening_pipeline.joblib").exists() else BASE_DIR
RESULTS_DIR = BASE_DIR / "models"          # JSON de résultats (benchmark_results.json, cv_benchmark_results.json)

CDC_CLEAN_PATH = PROCESSED_DIR / "cdc_clean.parquet"
CLINICAL_CLEAN_PATH = PROCESSED_DIR / "clinical_clean.parquet"

CDC_MODEL_PATH = MODELS_DIR / "cdc_screening_pipeline.joblib"
CLINICAL_MODEL_PATH = MODELS_DIR / "clinical_pipeline.joblib"
BENCHMARK_RESULTS_PATH = RESULTS_DIR / "benchmark_results.json"
CV_RESULTS_PATH = RESULTS_DIR / "cv_benchmark_results.json"

CDC_TARGET = "Diabetes_binary"
CLINICAL_TARGET = "diabetes"

# Fichiers sources explicites (on ne dépend plus de l'ordre alphabétique du dossier).
# NB : le rapport v7 a été produit à partir du fichier 012 dédoublonné AVANT binarisation
# (229 781 lignes). Voir data_loader.py pour le détail et l'option strict_dedup.
CDC_RAW_FILE_LEGACY = "diabetes_012_health_indicators_BRFSS2015.csv"
CDC_RAW_FILE_BINARY = "diabetes_binary_health_indicators_BRFSS2015.csv"
CLINICAL_RAW_FILE = "diabetes_prediction_dataset.csv"

# Protocole expérimental (identique à celui du rapport, section 2.5)
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
TARGET_RECALL = 0.80
N_BOOTSTRAP = 1000
