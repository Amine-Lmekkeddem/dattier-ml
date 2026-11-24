# 🌴 Dattier Disease Detection

Système de détection automatique de maladies et carences du palmier dattier à partir d'images, basé sur un modèle **ResNet18** (transfer learning). Projet réalisé dans le cadre d'un stage lié au Ministère de l'Agriculture.

## Résultats

- **Accuracy sur le test set : 95.09%**
- Architecture : ResNet18 (pré-entraîné ImageNet), fine-tuné en 2 phases
- 9 classes détectées : `black_scorch`, `fusarium_wilt_bayoud`, `healthy`, `leaf_spots`, `magnesium_deficiency`, `manganese_deficiency`, `parlatoria_blanca`, `potassium_deficiency`, `rachis_blight`
- Analyse d'interprétabilité par Grad-CAM incluse

## Structure du projet

```
dattier-disease-detection/
├── data/
│   ├── raw/                  # images brutes, par classe
│   ├── processed/            # images nettoyées, dédupliquées, standardisées
│   ├── duplicates/           # images écartées par la déduplication
│   ├── splits/                # train / val / test (stratifié 70/15/15)
│   └── reports/               # rapports du pipeline de données (csv, pkl, json)
├── notebooks/
│   ├── 00_data_preparation/   # standardisation des noms, split train/val/test
│   ├── 01_exploration.ipynb   # analyse exploratoire (EDA)
│   ├── 02_baseline.ipynb      # premier modèle, tests visuels des transforms
│   └── 04_gradcam_analysis.ipynb  # interprétabilité (Grad-CAM)
├── src/
│   ├── data_preparation/      # pipeline de déduplication (pHash + Union-Find)
│   ├── data/
│   │   ├── dataset.py          # classe Dataset PyTorch
│   │   └── preprocessing.py    # normalisation + augmentation
│   ├── models/
│   │   └── transfer_learning.py  # ResNet18 adapté (Dropout, freeze/unfreeze)
│   ├── training/
│   │   ├── train.py            # entraînement (warm-up + fine-tuning)
│   │   └── evaluate.py         # évaluation finale sur le test set
│   └── utils/
│       └── visualization.py    # Grad-CAM, analyse d'échecs
├── app/
│   └── streamlit_app.py       # application de démonstration
├── models/                     # modèle entraîné sauvegardé (best_model.pt)
├── reports/                    # livrables finaux (matrice de confusion, etc.)
├── requirements.txt
└── README.md
```

## Installation

1. Cloner le projet et se placer à la racine :
```bash
cd dattier-disease-detection
```

2. Créer un environnement virtuel (recommandé) :
```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux/Mac
```

3. Installer les dépendances :
```bash
pip install -r requirements.txt
```

## Utilisation

### 1. Préparation des données

Les notebooks dans `notebooks/00_data_preparation/` gèrent la standardisation des noms et le split train/val/test. Le pipeline de déduplication (`src/data_preparation/`) doit être exécuté au préalable sur les images brutes de `data/raw/`.

### 2. Entraînement du modèle

Depuis `src/training/` :
```bash
python train.py
```
Entraîne le modèle en 2 phases (warm-up puis fine-tuning), avec pondération des classes, weight decay et early stopping. Sauvegarde automatiquement le meilleur modèle dans `models/best_model.pt` et l'historique d'entraînement dans `data/reports/training_history.json`.

### 3. Évaluation

Depuis `src/training/` :
```bash
python evaluate.py
```
Évalue le modèle sur le test set (jamais utilisé pendant l'entraînement) : accuracy, rapport de classification par classe, matrice de confusion (sauvegardée dans `reports/`).

### 4. Application de démonstration

Depuis la racine du projet :
```bash
streamlit run app/streamlit_app.py
```
Permet d'uploader une image (ou plusieurs) et d'obtenir une prédiction avec niveau de confiance et visualisation Grad-CAM. Export des résultats en CSV disponible pour l'analyse par lot.

## Méthodologie

- **Nettoyage des données** : déduplication par hash perceptuel (pHash) + clustering Union-Find, avec révision manuelle des cas ambigus via un outil Streamlit dédié
- **Split stratifié** 70/15/15, vérifié sans fuite de données entre train/val/test
- **Transfer learning** : ResNet18 pré-entraîné sur ImageNet, entraînement en 2 phases (warm-up avec backbone gelé, puis fine-tuning complet à learning rate réduit)
- **Gestion du déséquilibre des classes** : pondération de la fonction de perte (inversement proportionnelle à la fréquence de chaque classe)
- **Réduction de l'overfitting** : Dropout, weight decay, early stopping
- **Interprétabilité** : Grad-CAM pour visualiser les zones d'attention du modèle, avec analyse comparative des cas d'erreur (failure analysis)

## Limites connues

- La classe `leaf_spots` (69 images, la plus rare du dataset) présente un recall plus faible (63.6%) que les autres classes, en raison du faible volume de données disponibles
- L'analyse Grad-CAM révèle deux mécanismes d'erreur distincts : absence de marqueur visuel discriminant sur certaines images, et ambiguïté chromatique réelle entre certaines classes aux symptômes visuellement proches (ex: `fusarium_wilt_bayoud` / `potassium_deficiency`)