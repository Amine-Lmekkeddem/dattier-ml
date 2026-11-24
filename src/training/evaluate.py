# Étape 1 : Imports, chargement du modèle et du test set

"""
evaluate.py — Évaluation finale du modèle sur le test set

Charge le meilleur modèle sauvegardé et l'évalue sur le test set
(jamais vu pendant l'entraînement) : accuracy, matrice de confusion,
rapport de classification par classe.
"""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

CURRENT_FILE = Path(__file__).resolve()
SRC_DIR = CURRENT_FILE.parent.parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.dataset import DattierDataset
from data.preprocessing import get_val_test_transform
from models.transfer_learning import create_model
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Étape 2 : Prédictions sur tout le test set

def get_predictions(model, dataloader, device):
    """
    Fait passer tout le dataset dans le modèle et collecte les prédictions
    ainsi que les vrais labels, pour analyse détaillée (matrice de confusion,
    rapport de classification).
    """
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    return all_preds, all_labels

# Étape 3 : Accuracy globale + rapport de classification par classe

def evaluate_and_report(preds, labels, class_names):
    """
    Calcule et affiche l'accuracy globale ainsi que le rapport de
    classification détaillé (precision, recall, f1-score) par classe.
    """
    accuracy = accuracy_score(labels, preds)
    print(f"\nAccuracy globale sur le test set : {accuracy:.4f} ({accuracy*100:.2f}%)")

    print("\nRapport de classification détaillé par classe :")
    report = classification_report(
        labels, preds, target_names=class_names, digits=3
    )
    print(report)

    return accuracy, report

# Étape 4 : Matrice de confusion

def plot_confusion_matrix(preds, labels, class_names, save_path=None):
    """
    Calcule et affiche la matrice de confusion, normalisée en pourcentage
    par ligne (vraie classe), pour une lecture comparable entre classes
    malgré leurs tailles différentes.
    """
    cm = confusion_matrix(labels, preds)
    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_normalized, cmap="Blues", vmin=0, vmax=100)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("Matrice de confusion (% par ligne, test set)")

    # Annotation de chaque case avec le % (et le compte brut entre parenthèses)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if cm[i, j] > 0:
                text_color = "white" if cm_normalized[i, j] > 50 else "black"
                ax.text(j, i, f"{cm_normalized[i, j]:.0f}%\n({cm[i, j]})",
                        ha="center", va="center", color=text_color, fontsize=8)

    plt.colorbar(im, ax=ax, label="% (par ligne)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Matrice de confusion sauvegardée : {save_path}")

    plt.show()

    return cm

# suite étape 1 
if __name__ == "__main__":

    # ------------------------------------------------------------------
    # Chemins
    # ------------------------------------------------------------------
    TEST_DIR = PROJECT_ROOT / "data" / "splits" / "test"
    MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pt"

    print(f"Dossier test : {TEST_DIR} (existe : {TEST_DIR.exists()})")
    print(f"Modèle       : {MODEL_PATH} (existe : {MODEL_PATH.exists()})")

    # ------------------------------------------------------------------
    # Dataset et DataLoader — test set, jamais utilisé jusqu'ici
    # ------------------------------------------------------------------
    test_dataset = DattierDataset(root_dir=TEST_DIR, transform=get_val_test_transform())
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    print(f"Images test : {len(test_dataset)}")
    print(f"Classes     : {test_dataset.classes}")

    # ------------------------------------------------------------------
    # Chargement du modèle : architecture + poids sauvegardés
    # ------------------------------------------------------------------
    model = create_model(num_classes=len(test_dataset.classes), pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()  # mode évaluation : désactive Dropout et le comportement train de BatchNorm

    print("\nModèle chargé avec succès, prêt pour l'évaluation.")
    
    # suite étape 2
    # ------------------------------------------------------------------
    # Prédictions sur tout le test set
    # ------------------------------------------------------------------
    preds, labels = get_predictions(model, test_loader, DEVICE)
    print(f"\nPrédictions collectées : {len(preds)} images")
    
    # suite étape 3 
    # ------------------------------------------------------------------
    # Accuracy globale + rapport de classification détaillé
    # ------------------------------------------------------------------
    accuracy, report = evaluate_and_report(preds, labels, test_dataset.classes)
    
    # suite étape 4 
    # ------------------------------------------------------------------
    # Matrice de confusion
    # ------------------------------------------------------------------
    REPORTS_DIR = PROJECT_ROOT / "reports"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CM_PATH = REPORTS_DIR / "confusion_matrix.png"

    cm = plot_confusion_matrix(preds, labels, test_dataset.classes, save_path=CM_PATH)
    

