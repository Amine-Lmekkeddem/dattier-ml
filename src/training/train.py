"""
train.py — Boucle d'entraînement pour Dattier Disease Detection

Entraîne un ResNet18 en 2 phases (warm-up puis fine-tuning) avec
pondération des classes pour gérer le déséquilibre du dataset.
"""

# ======================================================================
# ÉTAPE 1 — Imports et configuration de base
# (reste au niveau racine du fichier, jamais indenté)
# ======================================================================

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Chemin absolu vers train.py
CURRENT_FILE = Path(__file__).resolve()

# train.py se trouve dans :
# project/
# └── src/
#     └── training/
#         └── train.py
SRC_DIR = CURRENT_FILE.parent.parent
PROJECT_ROOT = SRC_DIR.parent

# Ajout de src/ au PYTHONPATH pour permettre les imports du projet
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.dataset import DattierDataset
from data.preprocessing import get_train_transform, get_val_test_transform
from models.transfer_learning import create_model, freeze_backbone

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================================
# ÉTAPE 3 — Fonction de calcul des poids de classes
# (définition de fonction : reste au niveau racine, jamais indentée)
# ======================================================================

def compute_class_weights(dataset):
    """
    Calcule un poids par classe, inversement proportionnel à sa fréquence.
    Formule : poids = total_images / (nb_classes * nb_images_classe)
    """
    labels = [label for _, label in dataset.samples]
    class_counts = np.bincount(labels, minlength=len(dataset.classes))

    total = len(labels)
    n_classes = len(dataset.classes)

    weights = total / (n_classes * class_counts)
    return torch.tensor(weights, dtype=torch.float32)


# ======================================================================
# ÉTAPE 4 — Fonction de création de l'optimiseur
# (définition de fonction : reste au niveau racine, jamais indentée)
# ======================================================================

# def get_optimizer(model, lr):
#     """Crée un optimiseur Adam sur les paramètres actuellement entraînables."""
#     trainable_params = [p for p in model.parameters() if p.requires_grad]
#     return torch.optim.Adam(trainable_params, lr=lr)

# Weight decay — modification de get_optimizer() dans train.py : pour réduire le surapprentissage (overfitting)

def get_optimizer(model, lr, weight_decay=1e-4):
    """Crée un optimiseur Adam sur les paramètres actuellement entraînables,
    avec weight decay (régularisation L2) pour réduire l'overfitting."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)

# ======================================================================
# ÉTAPE 5 — Fonction d'entraînement pour une epoch
# (définition de fonction : reste au niveau racine, jamais indentée)
# ======================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """
    Entraîne le modèle sur une epoch complète (tous les batches de train).
    Retourne la loss moyenne et l'accuracy sur cette epoch.
    """
    model.train()  # active le mode entraînement (important pour BatchNorm)

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ======================================================================
# ÉTAPE 6 — Fonction de validation
# (définition de fonction : reste au niveau racine, jamais indentée)
# ======================================================================

def validate(model, dataloader, criterion, device):
    """
    Évalue le modèle sur le set de validation (sans mise à jour des poids).
    Retourne la loss moyenne et l'accuracy sur ce set.
    """
    model.eval()  # désactive le comportement spécifique à l'entraînement (BatchNorm)

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ======================================================================
# ÉTAPE 2 (chargement données) + ÉTAPE 7 (boucle d'entraînement)
# Tout le code d'EXÉCUTION (pas les définitions) vit ici, protégé par
# le garde __main__ — obligatoire sur Windows pour que DataLoader avec
# num_workers > 0 fonctionne sans relancer le script en boucle.
# ======================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("CONFIGURATION")
    print("=" * 70)
    print(f"Fichier train.py       : {CURRENT_FILE}")
    print(f"Dossier src            : {SRC_DIR}")
    print(f"Racine du projet       : {PROJECT_ROOT}")
    print(f"Device utilisé         : {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU                    : {torch.cuda.get_device_name(0)}")
    else:
        print("GPU                    : non disponible")

    # ------------------------------------------------------------------
    # ÉTAPE 2 — Chemins des données
    # ------------------------------------------------------------------
    DATA_DIR = PROJECT_ROOT / "data" / "splits"
    TRAIN_DIR = DATA_DIR / "train"
    VAL_DIR = DATA_DIR / "val"

    print("\n" + "=" * 70)
    print("DONNÉES")
    print("=" * 70)
    print(f"Dossier train : {TRAIN_DIR}")
    print(f"Existe        : {TRAIN_DIR.exists()}")
    print(f"Dossier val   : {VAL_DIR}")
    print(f"Existe        : {VAL_DIR.exists()}")

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Le dossier d'entraînement est introuvable : {TRAIN_DIR}")
    if not VAL_DIR.exists():
        raise FileNotFoundError(f"Le dossier de validation est introuvable : {VAL_DIR}")

    # ------------------------------------------------------------------
    # ÉTAPE 2 — Hyperparamètres du data loading
    # NUM_WORKERS remonté à 2 : sûr maintenant grâce au garde __main__
    # ------------------------------------------------------------------
    BATCH_SIZE = 32
    NUM_WORKERS = 2

    # ------------------------------------------------------------------
    # ÉTAPE 2 — Datasets
    # ------------------------------------------------------------------
    train_dataset = DattierDataset(root_dir=TRAIN_DIR, transform=get_train_transform())
    val_dataset = DattierDataset(root_dir=VAL_DIR, transform=get_val_test_transform())

    print("\n" + "=" * 70)
    print("DATASETS")
    print("=" * 70)
    print(f"Images train : {len(train_dataset)}")
    print(f"Images val   : {len(val_dataset)}")

    # ------------------------------------------------------------------
    # ÉTAPE 2 — DataLoaders
    # ------------------------------------------------------------------
    train_loader = DataLoader(
        dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
    )
    val_loader = DataLoader(
        dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    print("\n" + "=" * 70)
    print("DATALOADERS")
    print("=" * 70)
    print(f"Batch size              : {BATCH_SIZE}")
    print(f"Workers                 : {NUM_WORKERS}")
    print(f"Nombre de batches train : {len(train_loader)}")
    print(f"Nombre de batches val   : {len(val_loader)}")

    # ------------------------------------------------------------------
    # ÉTAPE 3 — Calcul des poids de classes
    # ------------------------------------------------------------------
    class_weights = compute_class_weights(train_dataset)

    print("\n" + "=" * 70)
    print("POIDS DE CLASSES")
    print("=" * 70)
    for cls_name, weight in zip(train_dataset.classes, class_weights):
        print(f"  {cls_name}: {weight:.3f}")

    class_weights = class_weights.to(DEVICE)

    # ------------------------------------------------------------------
    # ÉTAPE 4 — Modèle, loss pondérée, learning rates
    # ------------------------------------------------------------------
    model = create_model(num_classes=len(train_dataset.classes), pretrained=True)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    LR_WARMUP = 1e-3       # phase 1 : seule fc s'entraîne, LR plus élevé
    LR_FINETUNE = 1e-4     # phase 2 : tout le réseau s'entraîne, LR plus faible

    # ------------------------------------------------------------------
    # ÉTAPE 7 — Configuration de l'entraînement complet
    # ------------------------------------------------------------------
    N_EPOCHS_WARMUP = 5
    N_EPOCHS_FINETUNE = 15

    MODELS_DIR = PROJECT_ROOT / "models"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_PATH = MODELS_DIR / "best_model.pt"

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
        "phase": [],
    }
    best_val_acc = 0.0

    # ------------------------------------------------------------------
    # ÉTAPE 7 — PHASE 1 : Warm-up (backbone gelé, seule fc s'entraîne)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PHASE 1 : WARM-UP (backbone gelé)")
    print("=" * 60)

    model = freeze_backbone(model, freeze=True)
    optimizer = get_optimizer(model, lr=LR_WARMUP)

    for epoch in range(1, N_EPOCHS_WARMUP + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

        print(f"[Warm-up {epoch}/{N_EPOCHS_WARMUP}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["phase"].append("warmup")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  -> Nouveau meilleur modèle sauvegardé (val_acc={val_acc:.4f})")

    # ------------------------------------------------------------------
    # ÉTAPE 7 — PHASE 2 : Fine-tuning (tout le réseau dégelé, LR plus faible)
    # ------------------------------------------------------------------
    # print("\n" + "=" * 60)
    # print("PHASE 2 : FINE-TUNING (backbone dégelé)")
    # print("=" * 60)

    # model = freeze_backbone(model, freeze=False)
    # optimizer = get_optimizer(model, lr=LR_FINETUNE)  # nouvel optimiseur, LR plus faible

    # for epoch in range(1, N_EPOCHS_FINETUNE + 1):
    #     train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
    #     val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

    #     print(f"[Fine-tune {epoch}/{N_EPOCHS_FINETUNE}] "
    #           f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
    #           f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    #     history["train_loss"].append(train_loss)
    #     history["train_acc"].append(train_acc)
    #     history["val_loss"].append(val_loss)
    #     history["val_acc"].append(val_acc)
    #     history["phase"].append("finetune")

    #     if val_acc > best_val_acc:
    #         best_val_acc = val_acc
    #         torch.save(model.state_dict(), BEST_MODEL_PATH)
    #         print(f"  -> Nouveau meilleur modèle sauvegardé (val_acc={val_acc:.4f})")

    # print(f"\nEntraînement terminé. Meilleure accuracy en validation : {best_val_acc:.4f}")
    # print(f"Modèle sauvegardé : {BEST_MODEL_PATH}")
    
    #  Early stopping — modification de la boucle Phase 2 (fine-tuning) : pour réduire le surapprentissage (overfitting)

    # ------------------------------------------------------------------
    # ÉTAPE 7 — PHASE 2 : Fine-tuning (tout le réseau dégelé, LR plus faible)
    # Avec early stopping basé sur val_loss
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PHASE 2 : FINE-TUNING (backbone dégelé)")
    print("=" * 60)

    model = freeze_backbone(model, freeze=False)
    optimizer = get_optimizer(model, lr=LR_FINETUNE)

    PATIENCE = 5
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, N_EPOCHS_FINETUNE + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

        print(f"[Fine-tune {epoch}/{N_EPOCHS_FINETUNE}] "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["phase"].append("finetune")

        # Sauvegarde du meilleur modèle (basé sur val_acc, comme avant)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  -> Nouveau meilleur modèle sauvegardé (val_acc={val_acc:.4f})")

        # Early stopping (basé sur val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  -> Pas d'amélioration du val_loss ({patience_counter}/{PATIENCE})")

        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping déclenché à l'epoch {epoch} "
                    f"(val_loss n'a pas progressé depuis {PATIENCE} epochs).")
            break

    # ------------------------------------------------------------------
    # Sauvegarde de l'historique d'entraînement (pour tracer les courbes)
    # ------------------------------------------------------------------
    import json

    REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH = REPORTS_DIR / "training_history.json"

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)

    print(f"Historique d'entraînement sauvegardé : {HISTORY_PATH}")


# ----------------------------------------------------------------------------------------------------------------------------

# # Étape 1 : Imports et configuration de base

# """
# train.py — Boucle d'entraînement pour Dattier Disease Detection

# Entraîne un ResNet18 en 2 phases (warm-up puis fine-tuning) avec
# pondération des classes pour gérer le déséquilibre du dataset.
# """

# import sys
# from pathlib import Path

# import numpy as np
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader


# # ======================================================================
# # 1. CONFIGURATION DES CHEMINS
# # ======================================================================

# # Chemin absolu vers train.py
# CURRENT_FILE = Path(__file__).resolve()

# # train.py se trouve dans :
# # project/
# # └── src/
# #     └── training/
# #         └── train.py
# #
# # Donc :
# # CURRENT_FILE.parent          -> src/training/
# # CURRENT_FILE.parent.parent   -> src/
# # CURRENT_FILE.parent.parent.parent -> project/

# SRC_DIR = CURRENT_FILE.parent.parent
# PROJECT_ROOT = SRC_DIR.parent

# # Ajout de src/ au PYTHONPATH pour permettre :
# # from data.dataset import ...
# # from models.transfer_learning import ...
# if str(SRC_DIR) not in sys.path:
#     sys.path.insert(0, str(SRC_DIR))


# # ======================================================================
# # 2. IMPORTS DU PROJET
# # ======================================================================

# from data.dataset import DattierDataset
# from data.preprocessing import get_train_transform, get_val_test_transform
# from models.transfer_learning import create_model, freeze_backbone


# # ======================================================================
# # 3. CONFIGURATION DU DEVICE
# # ======================================================================

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# print("=" * 70)
# print("CONFIGURATION")
# print("=" * 70)

# print(f"Fichier train.py       : {CURRENT_FILE}")
# print(f"Dossier src            : {SRC_DIR}")
# print(f"Racine du projet      : {PROJECT_ROOT}")
# print(f"Device utilisé        : {DEVICE}")

# if torch.cuda.is_available():
#     print(f"GPU                   : {torch.cuda.get_device_name(0)}")
# else:
#     print("GPU                   : non disponible")


# # Étape 2 : Chargement des données (DataLoaders train/val)

# # ======================================================================
# # 4. CONFIGURATION DES DONNÉES
# # ======================================================================

# DATA_DIR = PROJECT_ROOT / "data" / "splits"

# TRAIN_DIR = DATA_DIR / "train"
# VAL_DIR = DATA_DIR / "val"

# print("\n" + "=" * 70)
# print("DONNÉES")
# print("=" * 70)

# print(f"Dossier train : {TRAIN_DIR}")
# print(f"Existe       : {TRAIN_DIR.exists()}")

# print(f"Dossier val   : {VAL_DIR}")
# print(f"Existe       : {VAL_DIR.exists()}")


# # Vérification explicite des dossiers
# if not TRAIN_DIR.exists():
#     raise FileNotFoundError(
#         f"Le dossier d'entraînement est introuvable : {TRAIN_DIR}"
#     )

# if not VAL_DIR.exists():
#     raise FileNotFoundError(
#         f"Le dossier de validation est introuvable : {VAL_DIR}"
#     )


# # ======================================================================
# # 5. HYPERPARAMÈTRES DU DATA LOADING
# # ======================================================================

# BATCH_SIZE = 32
# NUM_WORKERS = 0 # 0 = pas de multiprocessing, évite le bug Windows spawn


# # ======================================================================
# # 6. DATASETS
# # ======================================================================

# train_dataset = DattierDataset(
#     root_dir=TRAIN_DIR,
#     transform=get_train_transform(),
# )

# val_dataset = DattierDataset(
#     root_dir=VAL_DIR,
#     transform=get_val_test_transform(),
# )

# print("\n" + "=" * 70)
# print("DATASETS")
# print("=" * 70)

# print(f"Images train : {len(train_dataset)}")
# print(f"Images val   : {len(val_dataset)}")


# # ======================================================================
# # 7. DATALOADERS
# # ======================================================================

# train_loader = DataLoader(
#     dataset=train_dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=True,
#     num_workers=NUM_WORKERS,
# )

# val_loader = DataLoader(
#     dataset=val_dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=False,
#     num_workers=NUM_WORKERS,
# )

# print("\n" + "=" * 70)
# print("DATALOADERS")
# print("=" * 70)

# print(f"Batch size          : {BATCH_SIZE}")
# print(f"Workers             : {NUM_WORKERS}")
# print(f"Nombre de batches train : {len(train_loader)}")
# print(f"Nombre de batches val   : {len(val_loader)}")

# # Étape 3 : Calcul des poids de classes (pondération de la loss)

# # ------------------------------------------------------------------
# # Calcul des poids de classes (pour gérer le déséquilibre)
# # ------------------------------------------------------------------
# def compute_class_weights(dataset):
#     """
#     Calcule un poids par classe, inversement proportionnel à sa fréquence.
#     Formule : poids = total_images / (nb_classes * nb_images_classe)
#     """
#     labels = [label for _, label in dataset.samples]
#     class_counts = np.bincount(labels, minlength=len(dataset.classes))

#     total = len(labels)
#     n_classes = len(dataset.classes)

#     weights = total / (n_classes * class_counts)
#     return torch.tensor(weights, dtype=torch.float32)

# class_weights = compute_class_weights(train_dataset)

# print("Poids calculés par classe :")
# for cls_name, weight in zip(train_dataset.classes, class_weights):
#     print(f"  {cls_name}: {weight:.3f}")

# class_weights = class_weights.to(DEVICE)

# # Étape 4 : Optimiseur et fonction de perte pondérée

# # ------------------------------------------------------------------
# # Modèle
# # ------------------------------------------------------------------
# model = create_model(num_classes=len(train_dataset.classes), pretrained=True)
# model = model.to(DEVICE)

# # ------------------------------------------------------------------
# # Fonction de perte — pondérée selon les poids de classes calculés
# # ------------------------------------------------------------------
# criterion = nn.CrossEntropyLoss(weight=class_weights)

# # ------------------------------------------------------------------
# # Optimiseurs — un LR différent selon la phase
# # ------------------------------------------------------------------
# LR_WARMUP = 1e-3       # phase 1 : seule fc s'entraîne, LR plus élevé
# LR_FINETUNE = 1e-4     # phase 2 : tout le réseau s'entraîne, LR plus faible

# def get_optimizer(model, lr):
#     """Crée un optimiseur Adam sur les paramètres actuellement entraînables."""
#     trainable_params = [p for p in model.parameters() if p.requires_grad]
#     return torch.optim.Adam(trainable_params, lr=lr)

# # Étape 5 : Fonction d'entraînement pour une epoch

# def train_one_epoch(model, dataloader, criterion, optimizer, device):
#     """
#     Entraîne le modèle sur une epoch complète (tous les batches de train).
#     Retourne la loss moyenne et l'accuracy sur cette epoch.
#     """
#     model.train()  # active le mode entraînement (important pour BatchNorm)

#     running_loss = 0.0
#     correct = 0
#     total = 0

#     for images, labels in dataloader:
#         images, labels = images.to(device), labels.to(device)

#         # Remise à zéro des gradients avant chaque batch
#         optimizer.zero_grad()

#         # Forward pass
#         outputs = model(images)
#         loss = criterion(outputs, labels)

#         # Backward pass + mise à jour des poids
#         loss.backward()
#         optimizer.step()

#         # Suivi des métriques
#         running_loss += loss.item() * images.size(0)
#         _, predicted = torch.max(outputs, 1)
#         correct += (predicted == labels).sum().item()
#         total += labels.size(0)

#     epoch_loss = running_loss / total
#     epoch_accuracy = correct / total

#     return epoch_loss, epoch_accuracy

# # Étape 6 : Fonction de validation

# def validate(model, dataloader, criterion, device):
#     """
#     Évalue le modèle sur le set de validation (sans mise à jour des poids).
#     Retourne la loss moyenne et l'accuracy sur ce set.
#     """
#     model.eval()  # désactive le comportement spécifique à l'entraînement (BatchNorm)

#     running_loss = 0.0
#     correct = 0
#     total = 0

#     with torch.no_grad():  # pas de calcul de gradients pendant la validation
#         for images, labels in dataloader:
#             images, labels = images.to(device), labels.to(device)

#             outputs = model(images)
#             loss = criterion(outputs, labels)

#             running_loss += loss.item() * images.size(0)
#             _, predicted = torch.max(outputs, 1)
#             correct += (predicted == labels).sum().item()
#             total += labels.size(0)

#     epoch_loss = running_loss / total
#     epoch_accuracy = correct / total

#     return epoch_loss, epoch_accuracy

# # Étape 7 : Boucle principale d'entraînement (warm-up + fine-tuning)

# # ------------------------------------------------------------------
# # Configuration de l'entraînement
# # ------------------------------------------------------------------
# N_EPOCHS_WARMUP = 1
# N_EPOCHS_FINETUNE = 2

# MODELS_DIR = PROJECT_ROOT / "models"
# MODELS_DIR.mkdir(parents=True, exist_ok=True)
# BEST_MODEL_PATH = MODELS_DIR / "best_model.pt"

# history = {
#     "train_loss": [], "train_acc": [],
#     "val_loss": [], "val_acc": [],
#     "phase": [],
# }

# best_val_acc = 0.0

# # ------------------------------------------------------------------
# # PHASE 1 : Warm-up (backbone gelé, seule fc s'entraîne)
# # ------------------------------------------------------------------
# print("=" * 60)
# print("PHASE 1 : WARM-UP (backbone gelé)")
# print("=" * 60)

# model = freeze_backbone(model, freeze=True)
# optimizer = get_optimizer(model, lr=LR_WARMUP)

# for epoch in range(1, N_EPOCHS_WARMUP + 1):
#     train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
#     val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

#     print(f"[Warm-up {epoch}/{N_EPOCHS_WARMUP}] "
#           f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
#           f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

#     history["train_loss"].append(train_loss)
#     history["train_acc"].append(train_acc)
#     history["val_loss"].append(val_loss)
#     history["val_acc"].append(val_acc)
#     history["phase"].append("warmup")

#     if val_acc > best_val_acc:
#         best_val_acc = val_acc
#         torch.save(model.state_dict(), BEST_MODEL_PATH)
#         print(f"  -> Nouveau meilleur modèle sauvegardé (val_acc={val_acc:.4f})")

# # ------------------------------------------------------------------
# # PHASE 2 : Fine-tuning (tout le réseau dégelé, LR plus faible)
# # ------------------------------------------------------------------
# print("\n" + "=" * 60)
# print("PHASE 2 : FINE-TUNING (backbone dégelé)")
# print("=" * 60)

# model = freeze_backbone(model, freeze=False)
# optimizer = get_optimizer(model, lr=LR_FINETUNE)  # nouvel optimiseur, LR plus faible

# for epoch in range(1, N_EPOCHS_FINETUNE + 1):
#     train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
#     val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

#     print(f"[Fine-tune {epoch}/{N_EPOCHS_FINETUNE}] "
#           f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
#           f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

#     history["train_loss"].append(train_loss)
#     history["train_acc"].append(train_acc)
#     history["val_loss"].append(val_loss)
#     history["val_acc"].append(val_acc)
#     history["phase"].append("finetune")

#     if val_acc > best_val_acc:
#         best_val_acc = val_acc
#         torch.save(model.state_dict(), BEST_MODEL_PATH)
#         print(f"  -> Nouveau meilleur modèle sauvegardé (val_acc={val_acc:.4f})")

# print(f"\nEntraînement terminé. Meilleure accuracy en validation : {best_val_acc:.4f}")
# print(f"Modèle sauvegardé : {BEST_MODEL_PATH}")