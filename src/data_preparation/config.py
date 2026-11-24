"""
============================================================
Configuration du pipeline de nettoyage du dataset
Projet : Dattier Disease Detection
============================================================
"""

from pathlib import Path

# ============================================================
# CHEMINS DU PROJET
# ============================================================

# Dossier contenant ce fichier
BASE_DIR = Path(__file__).resolve().parent

# Dataset
PROCESSED_DIR = BASE_DIR / "../../data/Processed"

# Dossiers générés automatiquement
REPORTS_DIR = BASE_DIR / "../../data/reports"
DUPLICATES_DIR = BASE_DIR / "../../data/duplicates"

# ============================================================
# EXTENSIONS D'IMAGES
# ============================================================

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}

# ============================================================
# PARAMÈTRES pHash
# ============================================================

# Taille du hash perceptuel
HASH_SIZE = 16

# Distance maximale de Hamming
HAMMING_THRESHOLD = 5

# ============================================================
# QUALITÉ DES IMAGES
# ============================================================

# Poids utilisés pour le calcul du score
QUALITY_WEIGHTS = {

    "resolution": 0.40,

    "sharpness": 0.35,

    "filesize": 0.15,

    "format": 0.10
}

# ============================================================
# RAPPORTS
# ============================================================

HASH_DATA_FILE = REPORTS_DIR / "hash_data.pkl"

NEAR_DUPLICATE_FILE = REPORTS_DIR / "near_duplicate_pairs.pkl"

CLUSTERS_FILE = REPORTS_DIR / "duplicate_clusters.pkl"

CSV_REPORT = REPORTS_DIR / "duplicates_report.csv"

SUMMARY_FILE = REPORTS_DIR / "summary.json"

# ============================================================
# VISUALISATION
# ============================================================

MAX_IMAGES_PER_CLUSTER_PREVIEW = 16

THUMBNAIL_SIZE = (256, 256)

# ============================================================
# PIPELINE
# ============================================================

AUTO_CREATE_DIRECTORIES = True

SAVE_INTERMEDIATE_FILES = True

# ============================================================
# DEBUG
# ============================================================

VERBOSE = True