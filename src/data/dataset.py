# Étape 1 : Imports et constructeur (__init__)

"""
dataset.py — Classe Dataset PyTorch pour Dattier Disease Detection

Charge les images depuis data/splits/{train,val,test}/<classe>/
et applique les transformations définies dans preprocessing.py.
"""

from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image


class DattierDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (str ou Path) : chemin vers le dossier du split
                                      (ex: "data/splits/train")
            transform : transformations à appliquer (depuis preprocessing.py)
        """
        self.root_dir = Path(root_dir)
        self.transform = transform

        # Liste des classes, triée alphabétiquement pour un mapping stable
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        # Étape 2 : Construction de la liste des chemins + labels
        
        # Construction de la liste (chemin_image, label) en parcourant
        # chaque sous-dossier de classe
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            label = self.class_to_idx[class_name]
            for img_path in sorted(class_dir.iterdir()):
                if img_path.is_file():
                    self.samples.append((img_path, label))

    # Étape 3 : Méthode __len__
    def __len__(self):
        """Retourne le nombre total d'images dans le dataset."""
        return len(self.samples)
    # Étape 4 : Méthode __getitem__
    def __getitem__(self, idx):
        """
        Charge et retourne l'image (transformée) + son label,
        pour l'index donné.
        """
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label