# 🌴 Dattier Disease Detection
### Phase 1 — Modèle d'intelligence artificielle et pipeline d'inférence

**Système intelligent de classification des maladies et carences du palmier dattier à partir d'images.**

Cette première phase porte sur la conception, l'entraînement et l'évaluation d'un modèle de Deep Learning basé sur **ResNet18 et Transfer Learning**.

Le système intègre également un pipeline de fiabilisation des prédictions comprenant le contrôle de la qualité des images, la détection des images hors sujet, la calibration des probabilités et l'interprétabilité avec Grad-CAM.

---

## 🌍 Architecture globale du projet

Ce travail s'inscrit dans un projet composé de trois phases complémentaires :

| Phase | Projet | Objectif |
|---|---|---|
| **Phase 1** | Dattier Disease Detection | Développement du modèle IA et du pipeline d'inférence. |
| **Phase 2** | Plateforme de gestion | Application métier pour les agents, administrateurs et experts. |
| **Phase 3** | PalmierScan | Portail public de diagnostic et plateforme d'apprentissage continu. |

### 🔗 Découvrir les trois phases

- 🧠 **Phase 1 — Modèle IA :** ce dépôt.
- 🖥️ **Phase 2 — Application métier :** [Consulter le dépôt GitHub](https://github.com/Amine-Lmekkeddem/dattier-app-v2.git).
- 🌴 **Phase 3 — PalmierScan :** [Consulter le dépôt GitHub](https://github.com/Amine-Lmekkeddem/dattier-platform.git).

Le lien technique entre les phases repose notamment sur un **bundle versionné du modèle IA**, contenant les poids, les références de détection hors sujet, les seuils de qualité, la température de calibration et un manifeste décrivant le modèle.

---

## 🎯 Objectif

Développer un système capable de reconnaître neuf catégories de maladies, carences et états sanitaires du palmier dattier à partir d'une photographie.

Le modèle doit non seulement produire une prédiction, mais aussi évaluer la fiabilité de l'image et de sa classification.

## 📊 Résultats expérimentaux

**Jeu de données : 2 579 images — 9 classes**

Répartition stratifiée : 70 % entraînement, 15 % validation et 15 % test.

| Ensemble | Nombre d'images |
|---|---:|
| Entraînement | 1 805 |
| Validation | 387 |
| Test | 387 |
| **Total** | **2 579** |

### Performances du modèle

| Métrique | Résultat |
|---|---:|
| Accuracy | **95,09 %** |
| F1-score macro | **0,923** |
| Recall de `leaf_spots` | 0,636 |

### Fiabilité du pipeline complet

Le pipeline complet a été évalué sur les mêmes 387 images de test.

| Résultat | Images | Pourcentage |
|---|---:|---:|
| Acceptées et classifiées | 318 | 82,2 % |
| Rejetées pour qualité insuffisante | 34 | 8,8 % |
| Rejetées comme hors sujet | 35 | 9,0 % |

La précision obtenue sur les 318 images acceptées est de **98,1 % (312/318)**.

Le système fournit donc une réponse sur 82,2 % des images, avec une précision de 98,1 % sur les réponses produites. Cette mesure est distincte de l'accuracy de 95,09 % calculée sur le jeu de test du classifieur.

## 🖼️ Visualisation des résultats

### Matrice de confusion

![Matrice de confusion](reports/confusion_matrix.png)

### Analyse d'une image et résultat de prédiction

<!-- Ajouter ici une capture réelle de l'application de démonstration -->

![Résultat de prédiction](docs/screenshots/prediction.png)

### Interprétabilité avec Grad-CAM

<!-- Ajouter ici une capture réelle de la visualisation Grad-CAM -->

![Analyse Grad-CAM](docs/screenshots/gradcam.png)

### Analyse par lot

<!-- Ajouter ici une capture réelle de l'analyse de plusieurs images -->

![Analyse par lot](docs/screenshots/batch-analysis.png)

---

## ⚙️ Architecture du pipeline d'inférence

```text
             Image en entrée
                    |
                    v
          Contrôle de qualité
           Flou / Luminosité
                    |
             +------+------+
             |             |
           Rejet         Acceptée
                           |
                           v
                 Classification ResNet18
                  Probabilités calibrées
                           |
                           v
                  Détection hors sujet
                   Mahalanobis + MSP
                           |
                  +--------+--------+
                  |                 |
                Rejet            Acceptée
                  |                 |
                  v                 v
             ood_rejected        Résultat
```

### 1. Classification — ResNet18

- Modèle pré-entraîné sur ImageNet.
- Transfer Learning en deux phases : warm-up du classifieur puis fine-tuning.
- Loss pondérée par classe.
- Dropout de 0,3 et weight decay.
- Early stopping.

### 2. Contrôle de qualité des images

Évaluation de la netteté et de la luminosité moyenne.

La netteté est mesurée par la variance du Laplacien après égalisation de l'histogramme. Les seuils sont calibrés sur le jeu d'entraînement.

### 3. Détection des images hors sujet (OOD)

Combinaison de deux signaux :

- Distance de Mahalanobis aux centroïdes de classes dans un espace de caractéristiques réduit par PCA.
- Maximum de probabilité Softmax (MSP).

Une image est rejetée si au moins l'un des deux signaux indique un comportement suspect.

### 4. Calibration de la confiance

Utilisation du Temperature Scaling appris sur le jeu de validation.

Cette opération ajuste les probabilités prédites sans modifier la classe sélectionnée.

### 5. Interprétabilité — Grad-CAM

Grad-CAM permet de visualiser les régions de l'image qui contribuent à la décision du modèle et d'analyser certains cas de mauvaise classification.

---

## 💻 Utilisation du pipeline

Le point d'entrée unique est :

`src/inference/pipeline.py`

Exemple :

```python
import sys

sys.path.insert(0, "src")

from PIL import Image
from inference.pipeline import DattierPipeline

pipe = DattierPipeline("models")

result = pipe.predict(Image.open("photo.jpg"))

print(result.status)
print(result.predicted_class)
print(result.confidence)
```

Les statuts possibles sont :

- `ok`
- `quality_rejected`
- `ood_rejected`

## 🚀 Installation

Python 3.11 est recommandé.

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

## 🧠 Entraînement et évaluation

Depuis la racine du projet :

```bash
python src/training/train.py
python src/training/evaluate.py
streamlit run app/streamlit_app.py
```

L'entraînement et l'application de démonstration nécessitent les données et un modèle entraîné.

## 📦 Export du modèle

Les poids entraînés et les données ne sont pas distribués dans ce dépôt.

Pour exporter un bundle versionné :

```bash
python scripts/export_bundle.py --version X.Y.Z
```

Le bundle contient notamment :

- Les poids du modèle.
- La référence de détection OOD.
- Les seuils de qualité.
- La température de calibration.
- Le fichier `manifest.json`.

Le manifeste décrit la version, le commit du code, l'ordre des classes, le prétraitement attendu, les métriques et les empreintes SHA-256 des fichiers.

**Important :** les projets qui consomment ce modèle doivent lire l'ordre des classes directement depuis le manifeste et ne pas le recopier manuellement.

Le fichier `quality_thresholds.pkl` utilise le format pickle. Il ne faut charger que des bundles dont les empreintes SHA-256 ont été vérifiées à partir du manifeste.

## 📁 Données

Les images ne sont pas distribuées avec le dépôt (`data/` est ignoré par Git).

Structure attendue :

```text
data/splits/
├── train/
│   └── <classe>/
├── val/
│   └── <classe>/
└── test/
    └── <classe>/
```

Les neuf classes sont :

1. `black_scorch`
2. `fusarium_wilt_bayoud`
3. `healthy`
4. `leaf_spots`
5. `magnesium_deficiency`
6. `manganese_deficiency`
7. `parlatoria_blanca`
8. `potassium_deficiency`
9. `rachis_blight`

La préparation des données comprend la déduplication par hash perceptuel, l'utilisation d'Union-Find, la révision manuelle des cas ambigus et un split stratifié avec `random_state=42`.

Cette démarche est documentée dans `notebooks/00_data_preparation/`.

## 🗂️ Structure du projet

```text
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── inference/
│   └── utils/
├── app/
│   └── streamlit_app.py
├── scripts/
├── notebooks/
├── reports/
├── docs/
│   └── screenshots/
└── requirements.txt
```

## ⚠️ Limites connues

- La classe `leaf_spots` présente un recall de 0,636, avec 69 images d'entraînement.
- Les taux de rejet varient selon les classes : de 6 % pour `rachis_blight` à 38 % pour `black_scorch` (16 images).
- Environ 10,6 % des vraies images sont rejetées à tort par le filtre hors sujet.
- La détection hors sujet n'a été vérifiée que sur six images hors sujet, un effectif insuffisant pour une évaluation statistique robuste.
- Le modèle était déjà bien calibré (ECE 0,0225). Le Temperature Scaling (T = 1,084) n'apporte pas de gain mesurable.
- Le système ne traite pas encore les problèmes de cadrage, de zoom, d'images contenant plusieurs objets et de décalage entre les images du dataset et les photographies de terrain.
- La qualité du dataset est hétérogène, notamment concernant les résolutions et les modes colorimétriques.

## 🔬 Perspectives

Les prochaines améliorations pourront porter sur :

- L'enrichissement des données provenant du terrain.
- L'amélioration de la reconnaissance des classes difficiles.
- La robustesse aux variations de cadrage et d'éclairage.
- L'amélioration de la détection hors sujet.
- L'intégration du modèle dans les plateformes applicatives des phases suivantes.

## 👨‍💻 Contexte du projet

Projet réalisé dans le cadre d'un stage, consacré à l'intelligence artificielle appliquée au diagnostic des maladies et carences du palmier dattier.

**Ce système constitue un outil d'aide au diagnostic. Ses prédictions ne remplacent pas l'expertise d'un spécialiste agricole.**
