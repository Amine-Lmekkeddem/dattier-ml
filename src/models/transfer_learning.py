# Étape 1 : Imports et chargement du ResNet18 pré-entraîné

"""
transfer_learning.py — Définition du modèle ResNet18 pour Dattier Disease Detection

Charge ResNet18 pré-entraîné sur ImageNet et adapte la dernière couche
pour la classification en 9 classes de maladies/carences du palmier dattier.
"""

import torch
import torch.nn as nn # contient les composants permettant de construire les réseaux de neurones. ex: nn.Conv2d(...) et nn.CrossEntropyLoss(...)
from torchvision import models # permet d'accéder aux architectures déjà implémentées dans torchvision. ex :models.resnet18()
from torchvision.models import ResNet18_Weights # permet de sélectionner précisément les poids pré-entraînés disponibles pour ResNet18.

NUM_CLASSES = 9


# def create_model(num_classes=NUM_CLASSES, pretrained=True):
#     """
#     Crée un modèle ResNet18, pré-entraîné sur ImageNet si pretrained=True,
#     avec la dernière couche adaptée au nombre de classes du projet.
#     """
#     weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
#     model = models.resnet18(weights=weights)

#     # Étape 2 : Remplacement de la couche finale (fc)

#     # Récupère dynamiquement le nombre de features en entrée de la couche fc
#     num_features = model.fc.in_features

#     # Remplace la couche finale : 512 -> 9 classes (au lieu de 512 -> 1000)
#     model.fc = nn.Linear(num_features, num_classes)

#     return model

# Dropout — modification de transfer_learning.py  : pour réduire le surapprentissage (overfitting)

def create_model(num_classes=NUM_CLASSES, pretrained=True, dropout_rate=0.3):
    """
    Crée un modèle ResNet18, pré-entraîné sur ImageNet si pretrained=True,
    avec la dernière couche adaptée au nombre de classes du projet,
    précédée d'un Dropout pour réduire l'overfitting.
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    num_features = model.fc.in_features

    # Remplace la couche finale par Dropout + Linear (au lieu de Linear seul)
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(num_features, num_classes),
    )

    return model


# Étape 3 : Stratégie de gel des couches (freezing)

def freeze_backbone(model, freeze=True):
    """
    Gèle ou dégèle toutes les couches du réseau SAUF la couche finale (fc).

    Args:
        model : le modèle ResNet18 (créé via create_model)
        freeze (bool) : True pour geler (phase warm-up),
                        False pour dégeler (phase fine-tuning)
    """
    for name, param in model.named_parameters():
        if "fc" not in name:  # on ne touche jamais à la couche finale
            param.requires_grad = not freeze

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Paramètres entraînables : {n_trainable:,} / {n_total:,} "
          f"({n_trainable/n_total*100:.1f}%)")

    return model