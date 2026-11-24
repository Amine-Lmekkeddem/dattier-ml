# """
# ============================================================
# Génération du rapport des doublons
# Projet : Dattier Disease Detection
# ============================================================

# Ce script :

# 1. Charge les clusters de doublons
# 2. Évalue la qualité des images
# 3. Choisit la meilleure image de chaque cluster
# 4. Génère un rapport CSV
# 5. Génère un résumé JSON

# Aucune image n'est déplacée ou supprimée ici.
# """

# from pathlib import Path
# import json

# import numpy as np
# import pandas as pd

# from config import (
#     CLUSTERS_FILE,
#     CSV_REPORT,
#     SUMMARY_FILE,
#     QUALITY_WEIGHTS,
# )

# from utils import (
#     load_pickle,
# )

# # ============================================================
# # Chargement des clusters
# # ============================================================

# print("=" * 60)
# print("Génération du rapport")
# print("=" * 60)

# clusters = load_pickle(CLUSTERS_FILE)

# print(f"\nClusters chargés : {len(clusters)}")


# # ============================================================
# # Fonctions utilitaires
# # ============================================================

# def normalize(values):
#     """
#     Normalise une liste entre 0 et 1.

#     Si toutes les valeurs sont identiques,
#     retourne uniquement des 1.0.
#     """

#     values = np.array(values, dtype=float)

#     if len(values) == 0:
#         return values

#     minimum = values.min()
#     maximum = values.max()

#     if maximum == minimum:
#         return np.ones(len(values))

#     return (values - minimum) / (maximum - minimum)


# # ============================================================
# # Score du format
# # ============================================================

# FORMAT_SCORE = {

#     "PNG": 1.00,

#     "TIFF": 0.98,

#     "BMP": 0.95,

#     "WEBP": 0.90,

#     "JPEG": 0.85,

#     "JPG": 0.85,

#     None: 0.80

# }


# # ============================================================
# # Calcul du score de qualité
# # ============================================================

# def compute_quality_scores(images):
#     """
#     Calcule un score de qualité pour toutes
#     les images d'un même cluster.

#     Le score est compris entre 0 et 1.
#     """

#     resolutions = [
#         img["resolution"]
#         for img in images
#     ]

#     sharpness = [
#         img["sharpness"]
#         for img in images
#     ]

#     filesizes = [
#         img["filesize"]
#         for img in images
#     ]

#     formats = [

#         FORMAT_SCORE.get(

#             img["format"],

#             0.80

#         )

#         for img in images

#     ]

#     resolution_score = normalize(resolutions)

#     sharpness_score = normalize(sharpness)

#     filesize_score = normalize(filesizes)

#     final_scores = []

#     for i in range(len(images)):

#         score = (

#             QUALITY_WEIGHTS["resolution"]
#             * resolution_score[i]

#             +

#             QUALITY_WEIGHTS["sharpness"]
#             * sharpness_score[i]

#             +

#             QUALITY_WEIGHTS["filesize"]
#             * filesize_score[i]

#             +

#             QUALITY_WEIGHTS["format"]
#             * formats[i]

#         )

#         final_scores.append(round(float(score), 4))

#     return final_scores


# # ============================================================
# # Structures du rapport
# # ============================================================

# rows = []

# summary = {

#     "total_clusters": len(clusters),

#     "duplicate_clusters": 0,

#     "single_clusters": 0,

#     "images_keep": 0,

#     "images_move": 0,

#     "images_review": 0,

#     "total_images": 0

# }

# print("\nAnalyse des clusters...\n")

# # ============================================================
# # Analyse des clusters
# # ============================================================

# for cluster in clusters:

#     cluster_id = cluster["cluster_id"]

#     images = cluster["images"]

#     cluster_size = cluster["size"]

#     summary["total_images"] += cluster_size

#     # --------------------------------------------------------
#     # Cluster contenant une seule image
#     # --------------------------------------------------------

#     if cluster_size == 1:

#         summary["single_clusters"] += 1

#         img = images[0]

#         rows.append({

#             "cluster_id": cluster_id,

#             "image_id": img["image_id"],

#             "class_name": img["class_name"],

#             "filename": img["filename"],

#             "path": str(img["path"]),

#             "width": img["width"],

#             "height": img["height"],

#             "resolution": img["resolution"],

#             "sharpness": round(img["sharpness"], 2),

#             "filesize": img["filesize"],

#             "format": img["format"],

#             "sha256": img["sha256"],

#             "quality_score": 1.0,

#             "rank": 1,

#             "action": "KEEP",

#             "reason": "Unique image"

#         })

#         summary["images_keep"] += 1

#         continue

#     # --------------------------------------------------------
#     # Cluster de doublons
#     # --------------------------------------------------------

#     summary["duplicate_clusters"] += 1

#     scores = compute_quality_scores(images)

#     for img, score in zip(images, scores):

#         img["quality_score"] = score

#     # --------------------------------------------------------
#     # Tri des images
#     # --------------------------------------------------------

#     ranked_images = sorted(

#         images,

#         key=lambda x: (

#             x["quality_score"],

#             x["resolution"],

#             x["sharpness"],

#             x["filesize"]

#         ),

#         reverse=True

#     )

#     # --------------------------------------------------------
#     # Détection d'égalité
#     # --------------------------------------------------------

#     best_score = ranked_images[0]["quality_score"]

#     best_images = [
#         img
#         for img in ranked_images
#         if img["quality_score"] == best_score
#     ]

#     review_cluster = len(best_images) > 1

#     # --------------------------------------------------------
#     # Construction des lignes
#     # --------------------------------------------------------

#     for rank, img in enumerate(ranked_images, start=1):

#         if review_cluster:

#             action = "REVIEW"

#             reason = "Several images have identical quality scores"

#             summary["images_review"] += 1

#         else:

#             if rank == 1:

#                 action = "KEEP"

#                 reason = "Best quality image"

#                 summary["images_keep"] += 1

#             else:

#                 action = "MOVE"

#                 reason = "Lower quality duplicate"

#                 summary["images_move"] += 1

#         rows.append({

#             "cluster_id": cluster_id,

#             "image_id": img["image_id"],

#             "class_name": img["class_name"],

#             "filename": img["filename"],

#             "path": str(img["path"]),

#             "width": img["width"],

#             "height": img["height"],

#             "resolution": img["resolution"],

#             "sharpness": round(img["sharpness"], 2),

#             "filesize": img["filesize"],

#             "format": img["format"],

#             "sha256": img["sha256"],

#             "quality_score": round(img["quality_score"], 4),

#             "rank": rank,

#             "action": action,

#             "reason": reason

#         })
        
# # ============================================================
# # Création du DataFrame
# # ============================================================

# print("\nCréation du rapport...\n")

# df = pd.DataFrame(rows)

# # ------------------------------------------------------------
# # Tri des résultats
# # ------------------------------------------------------------

# df.sort_values(
#     by=[
#         "cluster_id",
#         "rank"
#     ],
#     inplace=True
# )

# df.reset_index(
#     drop=True,
#     inplace=True
# )

# # ============================================================
# # Sauvegarde CSV
# # ============================================================

# csv_path = Path(CSV_REPORT)

# csv_path.parent.mkdir(
#     parents=True,
#     exist_ok=True
# )

# df.to_csv(
#     csv_path,
#     index=False,
#     encoding="utf-8-sig"
# )

# # ============================================================
# # Sauvegarde JSON
# # ============================================================

# summary_path = Path(SUMMARY_FILE)

# summary_path.parent.mkdir(
#     parents=True,
#     exist_ok=True
# )

# summary["total_rows"] = len(df)

# summary["keep_percentage"] = round(
#     summary["images_keep"] /
#     summary["total_images"] * 100,
#     2
# )

# summary["move_percentage"] = round(
#     summary["images_move"] /
#     summary["total_images"] * 100,
#     2
# )

# summary["review_percentage"] = round(
#     summary["images_review"] /
#     summary["total_images"] * 100,
#     2
# )

# with open(
#     summary_path,
#     "w",
#     encoding="utf-8"
# ) as f:

#     json.dump(
#         summary,
#         f,
#         indent=4,
#         ensure_ascii=False
#     )

# # ============================================================
# # Statistiques finales
# # ============================================================

# print("=" * 70)
# print("RÉSUMÉ DU RAPPORT")
# print("=" * 70)

# print(f"Clusters analysés            : {summary['total_clusters']}")
# print(f"Clusters uniques             : {summary['single_clusters']}")
# print(f"Clusters de doublons         : {summary['duplicate_clusters']}")
# print()

# print(f"Images analysées             : {summary['total_images']}")
# print(f"Images KEEP                 : {summary['images_keep']}")
# print(f"Images MOVE                 : {summary['images_move']}")
# print(f"Images REVIEW               : {summary['images_review']}")
# print()

# print(f"KEEP (%)                    : {summary['keep_percentage']} %")
# print(f"MOVE (%)                    : {summary['move_percentage']} %")
# print(f"REVIEW (%)                  : {summary['review_percentage']} %")

# print("=" * 70)

# # ============================================================
# # Aperçu du rapport
# # ============================================================

# print("\nPremières décisions :\n")

# preview_columns = [

#     "cluster_id",

#     "class_name",

#     "filename",

#     "quality_score",

#     "rank",

#     "action"

# ]

# print(

#     df[preview_columns]

#     .head(20)

#     .to_string(index=False)

# )

# # ============================================================
# # Sauvegarde
# # ============================================================

# print("\n" + "=" * 70)

# print("Rapports générés avec succès")

# print("=" * 70)

# print(f"\nCSV : {csv_path}")

# print(f"JSON : {summary_path}")

# print()

# print("Pipeline terminé.")

# print("=" * 70)

"""
============================================================
Génération du rapport des doublons
Projet : Dattier Disease Detection
============================================================

Ce script :

1. Charge les clusters de doublons
2. Évalue la qualité des images
3. Choisit la meilleure image de chaque cluster
4. Génère un rapport CSV
5. Génère un résumé JSON

Aucune image n'est déplacée ou supprimée ici.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.data_preparation.config import (
    CLUSTERS_FILE,
    CSV_REPORT,
    SUMMARY_FILE,
    QUALITY_WEIGHTS,
)

from src.data_preparation.utils import (
    load_pickle,
)

# ============================================================
# Chargement des clusters
# ============================================================

print("=" * 60)
print("Génération du rapport")
print("=" * 60)

clusters = load_pickle(CLUSTERS_FILE)

print(f"\nClusters chargés : {len(clusters)}")


# ============================================================
# Score du format
# ============================================================

FORMAT_SCORE = {

    "PNG": 1.00,

    "TIFF": 0.98,

    "BMP": 0.95,

    "WEBP": 0.90,

    "JPEG": 0.85,

    "JPG": 0.85,

    None: 0.80

}


# ============================================================
# Statistiques globales (calculées UNE SEULE FOIS sur tout le
# dataset, pas par cluster) — nécessaire pour que les scores
# de qualité soient comparables entre clusters et reflètent
# les écarts réels de résolution / netteté / poids fichier.
# ============================================================

all_images = [img for c in clusters for img in c["images"]]

def _min_max(values):
    values = np.array(values, dtype=float)
    return float(values.min()), float(values.max())

RES_MIN, RES_MAX = _min_max([img["resolution"] for img in all_images])
SHARP_MIN, SHARP_MAX = _min_max([img["sharpness"] for img in all_images])
FILE_MIN, FILE_MAX = _min_max([img["filesize"] for img in all_images])


def normalize_global(value, vmin, vmax):
    """Normalise une valeur entre 0 et 1 par rapport aux bornes globales du dataset."""
    if vmax == vmin:
        return 1.0
    return (value - vmin) / (vmax - vmin)


# ============================================================
# Calcul du score de qualité
# ============================================================

def compute_quality_scores(images):
    """
    Calcule un score de qualité pour toutes
    les images d'un même cluster, à partir des
    bornes globales du dataset (pas locales au cluster).

    Le score est compris entre 0 et 1.
    """

    final_scores = []

    for img in images:

        resolution_score = normalize_global(
            img["resolution"], RES_MIN, RES_MAX
        )

        sharpness_score = normalize_global(
            img["sharpness"], SHARP_MIN, SHARP_MAX
        )

        filesize_score = normalize_global(
            img["filesize"], FILE_MIN, FILE_MAX
        )

        format_score = FORMAT_SCORE.get(img["format"], 0.80)

        score = (

            QUALITY_WEIGHTS["resolution"] * resolution_score

            + QUALITY_WEIGHTS["sharpness"] * sharpness_score

            + QUALITY_WEIGHTS["filesize"] * filesize_score

            + QUALITY_WEIGHTS["format"] * format_score

        )

        final_scores.append(round(float(score), 6))

    return final_scores


# ============================================================
# Structures du rapport
# ============================================================

rows = []

summary = {

    "total_clusters": len(clusters),

    "duplicate_clusters": 0,

    "single_clusters": 0,

    "mixed_class_clusters": 0,

    "images_keep": 0,

    "images_move": 0,

    "images_review": 0,

    "total_images": 0

}

print("\nAnalyse des clusters...\n")

# ============================================================
# Analyse des clusters
# ============================================================

for cluster in clusters:

    cluster_id = cluster["cluster_id"]

    images = cluster["images"]

    cluster_size = cluster["size"]

    summary["total_images"] += cluster_size

    class_names = sorted({img["class_name"] for img in images})

    is_mixed_class = len(class_names) > 1

    # --------------------------------------------------------
    # Cluster contenant une seule image
    # --------------------------------------------------------

    if cluster_size == 1:

        summary["single_clusters"] += 1

        img = images[0]

        rows.append({

            "cluster_id": cluster_id,

            "image_id": img["image_id"],

            "class_name": img["class_name"],

            "filename": img["filename"],

            "path": str(img["path"]),

            "width": img["width"],

            "height": img["height"],

            "resolution": img["resolution"],

            "sharpness": round(img["sharpness"], 2),

            "filesize": img["filesize"],

            "format": img["format"],

            "sha256": img["sha256"],

            "quality_score": 1.0,

            "rank": 1,

            "n_classes_in_cluster": 1,

            "action": "KEEP",

            "reason": "Unique image"

        })

        summary["images_keep"] += 1

        continue

    # --------------------------------------------------------
    # Cluster de doublons
    # --------------------------------------------------------

    summary["duplicate_clusters"] += 1

    if is_mixed_class:
        summary["mixed_class_clusters"] += 1

    scores = compute_quality_scores(images)

    for img, score in zip(images, scores):

        img["quality_score"] = score

    # --------------------------------------------------------
    # Tri des images
    # --------------------------------------------------------

    ranked_images = sorted(

        images,

        key=lambda x: (

            x["quality_score"],

            x["resolution"],

            x["sharpness"],

            x["filesize"]

        ),

        reverse=True

    )

    # --------------------------------------------------------
    # Détection d'égalité
    # --------------------------------------------------------

    best_score = ranked_images[0]["quality_score"]

    best_images = [
        img
        for img in ranked_images
        if abs(img["quality_score"] - best_score) < 1e-6
    ]

    distinct_sha_at_best = {img["sha256"] for img in best_images}

    # Égalité "vraie" : plusieurs fichiers DIFFÉRENTS (sha256 distincts)
    # ont le même score -> ambiguïté réelle, nécessite une revue humaine.
    genuine_tie = len(best_images) > 1 and len(distinct_sha_at_best) > 1

    # Égalité "fausse" : l'égalité vient uniquement du fait que ce sont
    # des copies bit-à-bit du même fichier (même sha256) -> aucune
    # ambiguïté réelle, on peut résoudre automatiquement.
    exact_dup_tie = len(best_images) > 1 and len(distinct_sha_at_best) == 1

    review_cluster = genuine_tie

    # --------------------------------------------------------
    # Construction des lignes
    # --------------------------------------------------------

    for rank, img in enumerate(ranked_images, start=1):

        if is_mixed_class:

            action = "REVIEW"

            reason = (
                "Cluster mixes multiple classes ("
                + ", ".join(class_names)
                + ") — manual review required before any deletion"
            )

            summary["images_review"] += 1

        elif review_cluster:

            action = "REVIEW"

            reason = "Several DIFFERENT images have identical quality scores"

            summary["images_review"] += 1

        else:

            if rank == 1:

                action = "KEEP"

                reason = "Best quality image"

                summary["images_keep"] += 1

            else:

                action = "MOVE"

                if exact_dup_tie and img["sha256"] == ranked_images[0]["sha256"]:

                    reason = "Exact duplicate (identical SHA-256) of kept image"

                else:

                    reason = "Lower quality duplicate"

                summary["images_move"] += 1

        rows.append({

            "cluster_id": cluster_id,

            "image_id": img["image_id"],

            "class_name": img["class_name"],

            "filename": img["filename"],

            "path": str(img["path"]),

            "width": img["width"],

            "height": img["height"],

            "resolution": img["resolution"],

            "sharpness": round(img["sharpness"], 2),

            "filesize": img["filesize"],

            "format": img["format"],

            "sha256": img["sha256"],

            "quality_score": round(img["quality_score"], 6),

            "rank": rank,

            "n_classes_in_cluster": len(class_names),

            "action": action,

            "reason": reason

        })
# ============================================================
# Création du DataFrame
# ============================================================

print("\nCréation du rapport...\n")

df = pd.DataFrame(rows)

df.sort_values(by=["cluster_id", "rank"], inplace=True)

df.reset_index(drop=True, inplace=True)

# ============================================================
# Sauvegarde CSV
# ============================================================

csv_path = Path(CSV_REPORT)

csv_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(csv_path, index=False, encoding="utf-8-sig")

# ============================================================
# Sauvegarde JSON
# ============================================================

summary_path = Path(SUMMARY_FILE)

summary_path.parent.mkdir(parents=True, exist_ok=True)

summary["total_rows"] = len(df)

summary["keep_percentage"] = round(
    summary["images_keep"] / summary["total_images"] * 100, 2
)

summary["move_percentage"] = round(
    summary["images_move"] / summary["total_images"] * 100, 2
)

summary["review_percentage"] = round(
    summary["images_review"] / summary["total_images"] * 100, 2
)

with open(summary_path, "w", encoding="utf-8") as f:

    json.dump(summary, f, indent=4, ensure_ascii=False)

# ============================================================
# Statistiques finales
# ============================================================

print("=" * 70)
print("RÉSUMÉ DU RAPPORT")
print("=" * 70)

print(f"Clusters analysés            : {summary['total_clusters']}")
print(f"Clusters uniques             : {summary['single_clusters']}")
print(f"Clusters de doublons         : {summary['duplicate_clusters']}")
print(f"Clusters classes mélangées   : {summary['mixed_class_clusters']}")
print()

print(f"Images analysées             : {summary['total_images']}")
print(f"Images KEEP                 : {summary['images_keep']}")
print(f"Images MOVE                 : {summary['images_move']}")
print(f"Images REVIEW               : {summary['images_review']}")
print()

print(f"KEEP (%)                    : {summary['keep_percentage']} %")
print(f"MOVE (%)                    : {summary['move_percentage']} %")
print(f"REVIEW (%)                  : {summary['review_percentage']} %")

print("=" * 70)

if summary["mixed_class_clusters"] > 0:
    print(
        f"\n⚠️  ATTENTION : {summary['mixed_class_clusters']} cluster(s) "
        "mélangent plusieurs classes.\n"
        "   Ces clusters sont automatiquement mis en REVIEW et ne seront "
        "jamais\n   supprimés automatiquement. Vérifie-les manuellement "
        "dans le CSV\n   (colonne n_classes_in_cluster > 1) avant toute "
        "action."
    )

print("\nPremières décisions :\n")

preview_columns = [
    "cluster_id", "class_name", "filename",
    "quality_score", "rank", "n_classes_in_cluster", "action"
]

print(df[preview_columns].head(20).to_string(index=False))

print("\n" + "=" * 70)
print("Rapports générés avec succès")
print("=" * 70)
print(f"\nCSV : {csv_path}")
print(f"JSON : {summary_path}")
print()
print("Pipeline terminé.")
print("=" * 70)