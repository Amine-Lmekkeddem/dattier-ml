"""
============================================================
Détection des images identiques / quasi identiques
Projet : Dattier Disease Detection
============================================================
"""

import itertools

from config import (
    PROCESSED_DIR,
    REPORTS_DIR,
    HASH_SIZE,
    HAMMING_THRESHOLD,
    HASH_DATA_FILE,
    NEAR_DUPLICATE_FILE,
)

from utils import (
    ensure_directory,
    compute_all_hashes,
    save_pickle,
)

from tqdm import tqdm


# ============================================================
# Préparation
# ============================================================

ensure_directory(REPORTS_DIR)

print("=" * 60)
print("Détection des doublons")
print("=" * 60)

# ============================================================
# Lecture du dataset
# ============================================================

images = compute_all_hashes(PROCESSED_DIR)

print(f"\nNombre total d'images : {len(images)}")

# ============================================================
# Comparaison des pHash
# ============================================================

near_duplicate_pairs = []

total_pairs = len(images) * (len(images) - 1) // 2

print("\nComparaison des images...\n")

for img1, img2 in tqdm(
    itertools.combinations(images, 2),
    total=total_pairs,
    desc="Comparaison"
):

    distance = img1["phash"] - img2["phash"]

    if distance <= HAMMING_THRESHOLD:

        near_duplicate_pairs.append({

            "image1_id": img1["image_id"],
            "image2_id": img2["image_id"],

            "image1": img1,
            "image2": img2,

            "distance": distance,

            "same_class":
                img1["class_name"] == img2["class_name"],

            "same_sha256":
                img1["sha256"] == img2["sha256"]

        })

# ============================================================
# Sauvegarde
# ============================================================

save_pickle(images, HASH_DATA_FILE)

save_pickle(
    near_duplicate_pairs,
    NEAR_DUPLICATE_FILE
)

# ============================================================
# Statistiques
# ============================================================

exact_duplicates = sum(
    p["same_sha256"]
    for p in near_duplicate_pairs
)

same_class = sum(
    p["same_class"]
    for p in near_duplicate_pairs
)

different_class = len(near_duplicate_pairs) - same_class

print("\n" + "=" * 60)

print(f"Images analysées              : {len(images)}")

print(f"Paires similaires             : {len(near_duplicate_pairs)}")

print(f"Doublons exacts (SHA-256)     : {exact_duplicates}")

print(f"Paires même classe            : {same_class}")

print(f"Paires classes différentes    : {different_class}")

print("=" * 60)

# ============================================================
# Aperçu
# ============================================================

print("\nPremières paires détectées :\n")

for pair in near_duplicate_pairs[:20]:

    print(
        f"[d={pair['distance']}] "
        f"{pair['image1']['class_name']}/{pair['image1']['filename']} "
        f"<--> "
        f"{pair['image2']['class_name']}/{pair['image2']['filename']}"
    )

print("\nRésultats enregistrés :")
print(HASH_DATA_FILE)
print(NEAR_DUPLICATE_FILE)