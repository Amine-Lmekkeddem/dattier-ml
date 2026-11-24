# 🌴 Dattier Disease Detection — Phase 1 : modèle et pipeline d'inférence

Classification de maladies et carences du palmier dattier à partir d'une photo, avec un ResNet18 en transfer learning, un pipeline de fiabilisation (qualité d'image, détection des images hors-sujet, calibration de la confiance) et une interprétabilité par Grad-CAM. Projet réalisé dans le cadre d'un stage.

> Ce dépôt est la **Phase 1** d'un ensemble de trois projets liés :
> 1. **Phase 1 (ce dépôt)** : préparation des données, modèle, pipeline d'inférence, bundle versionné
> 2. Phase 2 — plateforme applicative (React, rôles agent / admin / expert, statistiques) : _[lien à ajouter]_
> 3. Phase 3 — portail public et espace d'administration pour collecter de nouvelles données : _[lien à ajouter]_
>
> Le lien entre les phases passe par le **bundle du modèle** (voir la section « Modèle »), qui n'est pas publié dans ce dépôt.

## Résultats

Jeu de données : 2579 images, 9 classes, split stratifié 70 / 15 / 15 (1805 / 387 / 387).

| Mesure (test set, 387 images) | Valeur |
|---|---|
| Accuracy | **95,09 %** |
| F1 macro | 0,923 |
| Classe la plus faible | `leaf_spots`, recall 0,636 (11 images de test) |

**Pipeline complet** (qualité → hors-sujet → classification), même jeu de test :

| | Images | Part |
|---|---|---|
| Acceptées et classifiées | 318 | 82,2 % |
| Rejetées par le contrôle de qualité | 34 | 8,8 % |
| Rejetées comme hors-sujet | 35 | 9,0 % |

La précision sur les 318 images acceptées est de 98,1 % (312/318). Ce chiffre n'est pas comparable à l'accuracy de 95,09 % : il porte sur un sous-ensemble filtré. La formulation exacte est que le système répond sur 82,2 % des images, avec 98,1 % de précision sur ses réponses.

![Matrice de confusion](reports/confusion_matrix.png)

## Fonctionnement

```
image ──► contrôle de qualité ──► classification (probas calibrées) ──► détection hors-sujet ──► résultat
          flou / luminosité        ResNet18 + temperature scaling        Mahalanobis (PCA) + MSP
              │ rejet                                                          │ rejet
              ▼                                                                ▼
        quality_rejected                                                  ood_rejected
```

- **Modèle** : ResNet18 pré-entraîné ImageNet, entraîné en deux phases (warm-up avec backbone gelé, puis fine-tuning), loss pondérée par classe, Dropout 0,3, weight decay, early stopping.
- **Qualité d'image** : netteté (variance du Laplacien après égalisation d'histogramme) et luminosité moyenne, seuils calibrés sur le train set.
- **Hors-sujet** : distance de Mahalanobis aux centroïdes de classes dans un espace de features réduit par PCA, combinée à la confiance softmax maximale. Une image est rejetée si l'un des deux signaux est suspect.
- **Calibration** : temperature scaling appris sur la validation. Il ne change jamais la classe prédite.
- **Interprétabilité** : Grad-CAM, avec analyse comparative des cas d'erreur.

Le point d'entrée unique est `src/inference/pipeline.py` :

```python
import sys
sys.path.insert(0, "src")
from PIL import Image
from inference.pipeline import DattierPipeline

pipe = DattierPipeline("models")
result = pipe.predict(Image.open("photo.jpg"))
print(result.status, result.predicted_class, result.confidence)
# status : "ok" | "quality_rejected" | "ood_rejected"
```

## Installation

Python 3.11 recommandé.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

## Modèle

Les poids entraînés et les images ne sont **pas publiés** : le modèle se reproduit avec `src/training/train.py` sur ses propres données (voir « Données »). L'application Streamlit et `src/inference/pipeline.py` nécessitent un modèle entraîné dans `models/`.

`python scripts/export_bundle.py --version X.Y.Z` assemble un bundle (poids, références OOD, seuils de qualité, température et `manifest.json`) pour un usage entre projets. Le manifest décrit la version, le commit du code, la **liste des classes dans l'ordre des sorties du modèle**, le prétraitement attendu, les métriques et les empreintes SHA-256 de chaque fichier. Tout projet qui consomme le modèle doit lire l'ordre des classes dans ce fichier, jamais le recopier.

> `quality_thresholds.pkl` est un fichier pickle : n'ouvre que des bundles dont les empreintes SHA-256 correspondent au manifest.

## Utilisation

Depuis la racine du projet.

```bash
python src/training/train.py          # entraînement (nécessite les données, voir ci-dessous)
python src/training/evaluate.py       # évaluation sur le test set
streamlit run app/streamlit_app.py    # application de démonstration
```

Scripts de mesure du pipeline : `scripts/measure_pipeline.py`, `scripts/diagnose_quality.py`, `scripts/check_test_integrity.py`, `scripts/restore_test_images.py`. Ils s'appuient sur `data/splits/` et sur le plan de split : ils documentent la démarche de mesure, mais ne tournent qu'avec les données.

## Données

Les images ne sont **pas distribuées** avec ce dépôt (`data/` est ignoré par git). Pour reproduire l'entraînement, la structure attendue est :

```
data/splits/
├── train/<classe>/*.png
├── val/<classe>/*.png
└── test/<classe>/*.png
```

avec 9 dossiers de classes : `black_scorch`, `fusarium_wilt_bayoud`, `healthy`, `leaf_spots`, `magnesium_deficiency`, `manganese_deficiency`, `parlatoria_blanca`, `potassium_deficiency`, `rachis_blight`.

Le pipeline de préparation (déduplication par hash perceptuel et Union-Find avec révision manuelle des cas ambigus, standardisation des noms, split stratifié avec `random_state=42`) est décrit dans `notebooks/00_data_preparation/`. Les notebooks sont versionnés sans leurs sorties.

## Structure

```
├── src/
│   ├── data/            dataset PyTorch, prétraitement et augmentation
│   ├── models/          ResNet18 adapté (Dropout, gel du backbone)
│   ├── training/        train.py, evaluate.py
│   ├── inference/       pipeline.py (point d'entrée unique)
│   └── utils/           Grad-CAM, qualité d'image, détection hors-sujet, calibration
├── app/                 application Streamlit de démonstration
├── scripts/             export du bundle, mesures et diagnostics
├── notebooks/           préparation des données, EDA, tests de chaque brique
├── reports/             figures des résultats
├── docs/
├── requirements.txt
└── config.yaml
```

## Limites connues

- **`leaf_spots`** (69 images d'entraînement) a un recall de 0,636. L'analyse Grad-CAM montre deux mécanismes d'erreur : absence de marqueur visuel net sur l'image, et ambiguïté chromatique entre classes proches (par exemple `fusarium_wilt_bayoud` et `potassium_deficiency`).
- **Rejet inégal selon les classes** : le taux de rejet cumulé du pipeline va de 6 % (`rachis_blight`) à 38 % (`black_scorch`, effectif de 16 images). Un seuil unique ne tient pas compte de l'hétérogénéité des sources d'images. Les critères de zones sombres et surexposées ont été désactivés, car ils pénalisaient les symptômes eux-mêmes.
- **Le filtre hors-sujet réduit le risque sans le supprimer** : environ 10,6 % des vraies images sont rejetées à tort, et sa capacité de détection n'a été vérifiée que sur 6 images hors-sujet, ce qui est trop peu pour une mesure statistique.
- **Calibration** : le modèle était déjà bien calibré (ECE 0,0225) ; le temperature scaling (T = 1,084) n'apporte pas de gain mesurable.
- **Non traité** : cadrage et zoom inadaptés, décalage entre les photos du dataset et celles du terrain, images à plusieurs objets, robustesse aux perturbations mineures, distinction entre un vrai symptôme et un artefact visuel.
- **Qualité hétérogène du dataset** : résolutions et modes colorimétriques différents selon les classes (par exemple `healthy` en 200×200).

Ce modèle est un outil d'aide au diagnostic : ses sorties ne remplacent pas l'avis d'un expert.
