"""
pipeline.py — Chaîne d'inférence unique pour Dattier Disease Detection.

Point d'entrée commun à toutes les interfaces (Streamlit, API, portail public).
Ordre des contrôles : qualité technique -> détection hors-sujet -> classification
avec confiance calibrée.
"""

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import torch

from data.preprocessing import get_val_test_transform
from models.transfer_learning import create_model
from utils.ood_detection import FeatureExtractor
from utils.image_quality import check_image_quality
from utils.calibration import apply_temperature
from utils.ood_detection import FeatureExtractor, detect_ood_combined


@dataclass
class PredictionResult:
    """Résultat d'une analyse, identique quelle que soit l'interface appelante."""
    status: str                      # "ok" | "quality_rejected" | "ood_rejected"
    predicted_class: str | None = None
    confidence: float | None = None  # confiance calibrée, entre 0 et 1
    probabilities: dict = field(default_factory=dict)   # {classe: proba calibrée}
    quality_issues: list = field(default_factory=list)  # messages si status = quality_rejected
    ood_details: dict = field(default_factory=dict)     # diagnostic technique si rejet OOD


class DattierPipeline:
    def __init__(self, models_dir, device=None):
        """
        Args:
            models_dir : dossier contenant best_model.pt, ood_reference.pt,
                         quality_thresholds.pkl et temperature.json
        """
        models_dir = Path(models_dir)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Références OOD (contiennent aussi la liste des classes : source unique)
        self.ood_ref = torch.load(models_dir / "ood_reference.pt", map_location=self.device)
        self.class_names = list(self.ood_ref["class_names"])

        # Modèle de classification
        self.model = create_model(num_classes=len(self.class_names), pretrained=False)
        self.model.load_state_dict(
            torch.load(models_dir / "best_model.pt", map_location=self.device)
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        # Seuils de qualité d'image
        with open(models_dir / "quality_thresholds.pkl", "rb") as f:
            self.quality_thresholds = pickle.load(f)

        # Température de calibration
        with open(models_dir / "temperature.json", "r") as f:
            self.temperature = json.load(f)["temperature"]

        self.transform = get_val_test_transform()

        # Extracteur de features créé UNE SEULE FOIS (évite l'accumulation de hooks)
        self.extractor = FeatureExtractor(self.model)
        
    def predict(self, image):
        """
        Analyse une image PIL et retourne un PredictionResult.
        Ordre : qualité technique -> hors-sujet -> classification calibrée.
        """
        image = image.convert("RGB")

        # 1. Qualité technique : inutile d'analyser une image inexploitable
        quality = check_image_quality(image, self.quality_thresholds)
        if quality["has_quality_issue"]:
            return PredictionResult(
                status="quality_rejected",
                quality_issues=quality["issues"],
            )

        # 2. Préprocessing
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # 3. Classification avec confiance calibrée
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = apply_temperature(logits, self.temperature).squeeze(0).cpu().numpy()

        predicted_idx = int(probs.argmax())
        probabilities = {name: float(p) for name, p in zip(self.class_names, probs)}

        # 4. Détection hors-sujet (extracteur réutilisé, pas recréé)
        ood = detect_ood_combined(
            self.model, input_tensor.squeeze(0),
            self.ood_ref["centroids_reduced"], self.ood_ref["thresholds_reduced"],
            self.ood_ref["inv_covariance"], self.ood_ref["pca"],
            self.ood_ref["msp_threshold"], self.device, self.class_names,
            extractor=self.extractor,
        )
        if ood["is_ood"]:
            return PredictionResult(status="ood_rejected", ood_details=ood)

        return PredictionResult(
            status="ok",
            predicted_class=self.class_names[predicted_idx],
            confidence=float(probs[predicted_idx]),
            probabilities=probabilities,
        )