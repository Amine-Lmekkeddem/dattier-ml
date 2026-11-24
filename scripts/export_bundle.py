"""Assemble le bundle du modèle (manifest.json + archive zip) pour une GitHub Release.
Usage, depuis la racine du projet : python scripts/export_bundle.py --version 1.0.0
"""
import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path

import torch

sys.path.insert(0, "src")
from data.preprocessing import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

MODELS = Path("models")
FILES = ["best_model.pt", "ood_reference.pt", "quality_thresholds.pkl", "temperature.json"]

# Métriques mesurées sur le test set complet. À mettre à jour si le modèle est réentraîné.
TEST_METRICS = {
    "n_images": 387,
    "accuracy": 0.9509,
    "macro_f1": 0.923,
    "pipeline_acceptance_rate": 0.822,
    "pipeline_precision_on_accepted": 0.981,
}
KNOWN_LIMITATIONS = [
    "leaf_spots (69 images d'entrainement) : recall 0.636 sur le test set",
    "taux de rejet du pipeline inegal selon les classes (6 % a 38 %)",
    "le filtre hors-sujet reduit le risque sans le supprimer",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


parser = argparse.ArgumentParser()
parser.add_argument("--version", required=True)
args = parser.parse_args()

missing = [f for f in FILES if not (MODELS / f).exists()]
if missing:
    sys.exit(f"Fichiers manquants dans models/ : {missing}")

ood_ref = torch.load(MODELS / "ood_reference.pt", map_location="cpu")
temperature = json.load(open(MODELS / "temperature.json"))["temperature"]
history = json.load(open("data/reports/training_history.json"))

manifest = {
    "name": "dattier-disease-detection",
    "version": args.version,
    "created": date.today().isoformat(),
    "code_commit": git("rev-parse", "HEAD"),
    "code_commit_dirty": bool(git("status", "--porcelain")),
    "architecture": "resnet18",
    "classes": list(ood_ref["class_names"]),
    "input": {
        "size": IMAGE_SIZE,
        "color_space": "RGB",
        "normalize_mean": IMAGENET_MEAN,
        "normalize_std": IMAGENET_STD,
    },
    "calibration": {"temperature": temperature},
    "ood": {"msp_threshold": ood_ref["msp_threshold"]},
    "metrics": {
        "validation_best_accuracy": max(history["val_acc"]),
        "test": TEST_METRICS,
    },
    "known_limitations": KNOWN_LIMITATIONS,
    "files": {f: {"sha256": sha256(MODELS / f), "bytes": (MODELS / f).stat().st_size} for f in FILES},
}

manifest_path = MODELS / "manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

Path("dist").mkdir(exist_ok=True)
archive = Path("dist") / f"dattier-model-v{args.version}.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES + ["manifest.json"]:
        z.write(MODELS / f, arcname=f)

print(f"manifest : {manifest_path}")
print(f"archive  : {archive} ({archive.stat().st_size / 1e6:.1f} Mo)")
print(f"commit   : {manifest['code_commit'][:8]} (modifications non commitées : {manifest['code_commit_dirty']})")
print(f"classes  : {len(manifest['classes'])}, T = {temperature:.3f}, val acc = {manifest['metrics']['validation_best_accuracy']:.4f}")