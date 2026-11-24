"""
============================================================
Fonctions utilitaires
Projet : Dattier Disease Detection
============================================================
"""

from pathlib import Path
import hashlib
import json
import pickle
import uuid

import cv2
import imagehash
from PIL import Image
from tqdm import tqdm

from src.data_preparation.config import (
    HASH_SIZE,
    SUPPORTED_EXTENSIONS,
)

# ============================================================
# DOSSIERS
# ============================================================

def ensure_directory(path: Path):
    """Crée un dossier s'il n'existe pas."""
    path.mkdir(parents=True, exist_ok=True)


# ============================================================
# IMAGES
# ============================================================

def is_image_file(path: Path) -> bool:
    """Vérifie si le fichier est une image supportée."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def load_image(path: Path):
    """Charge une image en RGB."""
    try:
        return Image.open(path).convert("RGB")
    except Exception as e:
        print(f"[ERREUR] Impossible de lire : {path}")
        print(e)
        return None


# ============================================================
# IDENTIFIANT UNIQUE
# ============================================================

def generate_image_id(path: Path) -> str:
    """
    Génère un identifiant stable basé sur
    le chemin relatif de l'image.
    """

    relative_path = str(path).replace("\\", "/")

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            relative_path
        )
    )


# ============================================================
# SHA256
# ============================================================

def compute_sha256(path: Path) -> str:
    """Calcule le SHA-256 d'un fichier."""

    sha = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(8192)

            if not chunk:
                break

            sha.update(chunk)

    return sha.hexdigest()


# ============================================================
# PHASH
# ============================================================

def compute_phash(path: Path, hash_size: int = HASH_SIZE):

    img = load_image(path)

    if img is None:
        return None

    return imagehash.phash(img, hash_size=hash_size)


# ============================================================
# MÉTADONNÉES
# ============================================================

def get_image_metadata(path: Path):

    img = load_image(path)

    if img is None:
        return None

    width, height = img.size

    resolution = width * height

    filesize = path.stat().st_size

    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if gray is None:
        sharpness = 0
    else:
        sharpness = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

    return {

        "image_id": generate_image_id(path),

        "path": path,

        "filename": path.name,

        "class_name": path.parent.name,

        "width": width,

        "height": height,

        "resolution": resolution,

        "filesize": filesize,

        "sharpness": float(sharpness),

        "format": img.format,

        "sha256": compute_sha256(path),

        "phash": compute_phash(path)

    }


# ============================================================
# DATASET
# ============================================================

def compute_all_hashes(processed_dir: Path):

    images = []

    class_dirs = sorted(
        [
            d
            for d in processed_dir.iterdir()
            if d.is_dir()
        ]
    )

    print("\nAnalyse du dataset...\n")

    for class_dir in class_dirs:

        image_files = sorted(class_dir.iterdir())

        for img_path in tqdm(
            image_files,
            desc=class_dir.name
        ):

            if not is_image_file(img_path):
                continue

            info = get_image_metadata(img_path)

            if info is None:
                continue

            images.append(info)

    return images


# ============================================================
# PICKLE
# ============================================================

def save_pickle(data, path: Path):

    with open(path, "wb") as f:
        pickle.dump(data, f)


def load_pickle(path: Path):

    with open(path, "rb") as f:
        return pickle.load(f)


# ============================================================
# JSON
# ============================================================

def save_json(data, path: Path):

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )


def load_json(path: Path):

    with open(path, "r", encoding="utf-8") as f:

        return json.load(f)