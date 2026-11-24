a stratégie que je te recommande

Pour ton projet de détection des maladies du palmier dattier, je mettrais en place ce pipeline :

Calcul des pHash.
Détection des paires similaires.
Construction des clusters.
Vérification des classes dans chaque cluster.
Si le cluster contient plusieurs classes → aucune suppression, le cluster est signalé dans un rapport.
Si le cluster appartient à une seule classe → calcul du score de qualité et conservation de la meilleure image.
Déplacement des autres images dans duplicates/.
Génération d'un rapport CSV indiquant :
l'image conservée ;
les images déplacées ;
leur score de qualité ;
leur classe ;
leur identifiant de cluster.
--------------
Ce que je propose

Nous allons coder cela proprement, comme dans un vrai projet de recherche ou industriel, en 5 scripts indépendants :

utils.py → calcul des pHash et du score de qualité.
detect_duplicates.py → détection des paires similaires.
build_clusters.py → création des clusters avec Union-Find.
generate_report.py → génération du rapport CSV et choix de la meilleure image.
move_duplicates.py → déplacement des doublons uniquement après validation.




# ----
dattier-disease-detection/
├── data/
│   ├── raw/
│   │   ├── black_scorch/
│   │   ├── fusarium_wilt_bayoud/
│   │   ├── healthy/
│   │   ├── leaf_spots/
│   │   ├── magnesium_deficiency/
│   │   ├── manganese_deficiency/
│   │   ├── parlatoria_blanca/
│   │   ├── potassium_deficiency/
│   │   └── rachis_blight/
│   ├── processed/                    # images nettoyées, dédupliquées, renommées
│   ├── duplicates/                   # images écartées par la déduplication
│   ├── splits/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── reports/                      # csv/pkl du pipeline (dédup, split, etc.)
│
├── notebooks/
│   ├── 00_data_preparation/
│   │   ├── 01_standardize_names.ipynb
│   │   └── 02_train_val_test_split.ipynb
│   ├── 01_exploration.ipynb          # EDA : distribution classes, exemples, stats
│   ├── 02_baseline.ipynb             # premier modèle simple, tests visuels transforms
│   └── 03_experiments.ipynb          # comparaison d'architectures
│
├── src/
│   ├── data_preparation/             # scripts actuels de dédup
│   │   ├── detect_duplicates.py
│   │   ├── build_clusters.py
│   │   ├── generate_report.py
│   │   ├── apply_duplicate_report.py
│   │   ├── review_tool.py
│   │   ├── check_review_status.py
│   │   ├── config.py
│   │   └── utils.py
│   ├── data/
│   │   ├── dataset.py                # classe Dataset PyTorch
│   │   └── preprocessing.py          # normalisation + augmentation (transforms)
│   ├── models/
│   │   ├── cnn_baseline.py
│   │   └── transfer_learning.py      # ResNet18 fine-tuné
│   ├── training/
│   │   ├── train.py
│   │   └── evaluate.py
│   └── utils/
│       ├── config.py                 # hyperparamètres centralisés (training)
│       └── visualization.py          # Grad-CAM, courbes
│
├── app/
│   ├── streamlit_app.py
│   └── model_inference.py
│
├── models/                           # modèles entraînés sauvegardés (.pt)
├── reports/                          # résultats finaux / rapport pour le Ministère
├── docs/
│   └── strategy.md
├── requirements.txt
├── README.md
└── config.yaml

