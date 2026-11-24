# Étape 1 : Imports et structure de la classe GradCAM

"""
visualization.py — Grad-CAM pour Dattier Disease Detection

Génère des cartes de chaleur (heatmaps) montrant les zones de l'image
sur lesquelles le modèle s'est basé pour sa prédiction.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2


class GradCAM:
    """
    Implémente Grad-CAM pour un modèle CNN (ici, ResNet18).
    Capture les activations et gradients de la dernière couche
    convolutionnelle pour produire une heatmap d'attention.
    """

    def __init__(self, model, target_layer):
        """
        Args:
            model : le modèle PyTorch (déjà chargé avec ses poids, en mode eval)
            target_layer : la couche convolutionnelle à observer
                            (pour ResNet18 : model.layer4[-1], le dernier bloc conv)
        """
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        
    # Étape 2 : Les hooks (capture des activations et gradients)
    def _save_activation(self, module, input, output):
        """Hook forward : capture les activations de la couche cible."""
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        """Hook backward : capture les gradients qui traversent la couche cible."""
        self.gradients = grad_output[0].detach()

    def _register_hooks(self):
        """Attache les hooks à la couche cible."""
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)
        
    # Étape 3 : Méthode generate() — calcul de la heatmap
    def generate(self, input_tensor, target_class=None):
        """
        Génère la heatmap Grad-CAM pour une image donnée.

        Args:
            input_tensor : image préprocessée, shape [1, 3, 224, 224]
                            (batch de 1 image, déjà normalisée)
            target_class : indice de la classe à expliquer.
                            Si None, utilise la classe prédite par le modèle.

        Returns:
            heatmap : carte 2D numpy, valeurs entre 0 et 1
            predicted_class : indice de la classe prédite par le modèle
        """
        self._register_hooks()

        # 1. Forward pass
        self.model.zero_grad()
        output = self.model(input_tensor)  # shape [1, num_classes]
        predicted_class = output.argmax(dim=1).item()

        # 2. Choix de la classe cible
        if target_class is None:
            target_class = predicted_class

        # 3. Backward pass ciblé sur le score de cette classe uniquement
        score = output[0, target_class]
        score.backward()

        # 4. Poids : moyenne globale des gradients par canal
        # self.gradients shape : [1, 512, 7, 7] -> moyenne sur (7,7) -> [512]
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # 5. Combinaison pondérée des activations
        # self.activations shape : [1, 512, 7, 7]
        weighted_activations = (weights * self.activations).sum(dim=1, keepdim=True)

        # 6. ReLU — on ne garde que les contributions positives
        heatmap = F.relu(weighted_activations)

        # 7. Normalisation entre 0 et 1
        heatmap = heatmap.squeeze().cpu().numpy()
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap, predicted_class
    

# Étape 4 : Fonction d'affichage (superposition heatmap + image)
def denormalize_image(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """Inverse la normalisation ImageNet pour affichage (valeurs 0-1)."""
    tensor = tensor.clone().cpu()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return torch.clamp(tensor, 0, 1).permute(1, 2, 0).numpy()


def show_gradcam(image_tensor, heatmap, predicted_class, true_class, class_names, alpha=0.5):
    """
    Affiche l'image originale, la heatmap seule, et leur superposition.

    Args:
        image_tensor : image normalisée, shape [3, 224, 224] (sans dimension batch)
        heatmap : carte 2D numpy issue de GradCAM.generate(), valeurs 0-1
        predicted_class, true_class : indices numériques des classes
        class_names : liste des noms de classes (pour affichage lisible)
        alpha : transparence de la heatmap superposée (0=invisible, 1=opaque)
    """
    # Dé-normalisation de l'image originale
    image_np = denormalize_image(image_tensor)

    # Redimensionnement de la heatmap à la taille de l'image (7x7 -> 224x224)
    heatmap_resized = cv2.resize(heatmap, (image_np.shape[1], image_np.shape[0]))

    # Application d'une colormap (jet) sur la heatmap
    heatmap_colored = plt.cm.jet(heatmap_resized)[:, :, :3]  # enlève le canal alpha

    # Superposition : combinaison pondérée image + heatmap colorée
    overlay = (1 - alpha) * image_np + alpha * heatmap_colored
    overlay = np.clip(overlay, 0, 1)

    # Affichage : 3 panneaux côte à côte
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image_np)
    axes[0].set_title(f"Image originale\nVraie classe : {class_names[true_class]}")
    axes[0].axis("off")

    axes[1].imshow(heatmap_resized, cmap="jet")
    axes[1].set_title("Heatmap Grad-CAM")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    correct = "✓" if predicted_class == true_class else "✗"
    axes[2].set_title(f"Superposition\nPrédit : {class_names[predicted_class]} {correct}")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()
    

# étape : Nouvelle fonction : show_failure_analysis()
def show_failure_analysis(model, image_tensor, true_label, class_names, gradcam, device, top_k=3):
    """
    Analyse complète d'une prédiction : compare Grad-CAM pour la vraie classe
    et la classe prédite, et affiche les probabilités (confiance) du modèle
    sur les top_k classes les plus probables.

    Args:
        model : modèle chargé, en mode eval
        image_tensor : image normalisée, shape [3, 224, 224] (sans batch)
        true_label : indice numérique de la vraie classe
        class_names : liste des noms de classes
        gradcam : instance de GradCAM déjà créée
        device : DEVICE (cpu/cuda)
        top_k : nombre de classes à afficher dans le graphique de confiance
    """
    input_tensor = image_tensor.unsqueeze(0).to(device)

    # ------------------------------------------------------------------
    # 1. Probabilités (confidence) via softmax
    # ------------------------------------------------------------------
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    predicted_class = int(probabilities.argmax())
    top_indices = probabilities.argsort()[::-1][:top_k]

    # ------------------------------------------------------------------
    # 2. Grad-CAM pour la vraie classe ET la classe prédite
    # ------------------------------------------------------------------
    heatmap_true, _ = gradcam.generate(input_tensor, target_class=true_label)
    heatmap_pred, _ = gradcam.generate(input_tensor, target_class=predicted_class)

    # ------------------------------------------------------------------
    # 3. Affichage : image | Grad-CAM(vraie classe) | Grad-CAM(prédite) | barres de confiance
    # ------------------------------------------------------------------
    image_np = denormalize_image(image_tensor)

    heatmap_true_resized = cv2.resize(heatmap_true, (image_np.shape[1], image_np.shape[0]))
    heatmap_pred_resized = cv2.resize(heatmap_pred, (image_np.shape[1], image_np.shape[0]))

    overlay_true = 0.5 * image_np + 0.5 * plt.cm.jet(heatmap_true_resized)[:, :, :3]
    overlay_pred = 0.5 * image_np + 0.5 * plt.cm.jet(heatmap_pred_resized)[:, :, :3]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(image_np)
    axes[0].set_title(f"Image originale\nVraie classe : {class_names[true_label]}")
    axes[0].axis("off")

    axes[1].imshow(np.clip(overlay_true, 0, 1))
    axes[1].set_title(f"Grad-CAM ciblé sur\nvraie classe : {class_names[true_label]}")
    axes[1].axis("off")

    correct = "✓" if predicted_class == true_label else "✗"
    axes[2].imshow(np.clip(overlay_pred, 0, 1))
    axes[2].set_title(f"Grad-CAM ciblé sur\nprédiction : {class_names[predicted_class]} {correct}")
    axes[2].axis("off")

    # Graphique de confiance (top_k classes)
    top_names = [class_names[i] for i in top_indices]
    top_probs = [probabilities[i] for i in top_indices]
    colors = ["green" if i == true_label else "red" if i == predicted_class else "gray"
              for i in top_indices]

    axes[3].barh(top_names[::-1], top_probs[::-1], color=colors[::-1])
    axes[3].set_xlabel("Probabilité")
    axes[3].set_title("Confiance du modèle (top classes)")
    axes[3].set_xlim(0, 1)

    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------------------
    # Résumé texte
    # ------------------------------------------------------------------
    print(f"Vraie classe      : {class_names[true_label]}")
    print(f"Classe prédite    : {class_names[predicted_class]} ({'correct' if predicted_class == true_label else 'ERREUR'})")
    print(f"\nTop {top_k} probabilités :")
    for idx in top_indices:
        marker = " <- vraie classe" if idx == true_label else (" <- prédiction" if idx == predicted_class else "")
        print(f"  {class_names[idx]:25s} {probabilities[idx]:.3f}{marker}")