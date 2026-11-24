"""
============================================================
Construction des clusters de doublons
Projet : Dattier Disease Detection
============================================================
"""

from collections import defaultdict

from config import (
    CLUSTERS_FILE,
    HASH_DATA_FILE,
    NEAR_DUPLICATE_FILE,
)

from utils import (
    load_pickle,
    save_pickle,
)


# ============================================================
# UNION FIND
# ============================================================

class UnionFind:

    def __init__(self):
        self.parent = {}
        self.rank = {}

    def add(self, x):

        if x not in self.parent:

            self.parent[x] = x

            self.rank[x] = 0

    def find(self, x):

        if self.parent[x] != x:

            self.parent[x] = self.find(self.parent[x])

        return self.parent[x]

    def union(self, x, y):

        root_x = self.find(x)

        root_y = self.find(y)

        if root_x == root_y:
            return

        if self.rank[root_x] < self.rank[root_y]:

            self.parent[root_x] = root_y

        elif self.rank[root_x] > self.rank[root_y]:

            self.parent[root_y] = root_x

        else:

            self.parent[root_y] = root_x

            self.rank[root_x] += 1


# ============================================================
# Chargement
# ============================================================

print("=" * 60)
print("Construction des clusters")
print("=" * 60)

images = load_pickle(HASH_DATA_FILE)

pairs = load_pickle(NEAR_DUPLICATE_FILE)

# ============================================================
# Index des images
# ============================================================

image_index = {}

for img in images:

    image_index[img["image_id"]] = img

# ============================================================
# Initialisation
# ============================================================

uf = UnionFind()

for img in images:

    uf.add(img["image_id"])

# ============================================================
# Fusion des doublons
# ============================================================

for pair in pairs:

    uf.union(

        pair["image1_id"],

        pair["image2_id"]

    )

# ============================================================
# Construction des clusters
# ============================================================

clusters = defaultdict(list)

for img in images:

    root = uf.find(img["image_id"])

    clusters[root].append(img)

# ============================================================
# Numérotation
# ============================================================

cluster_list = []

for cluster_id, (_, imgs) in enumerate(
    clusters.items(),
    start=1
):

    classes = sorted({

        img["class_name"]

        for img in imgs

    })

    cluster_list.append({

        "cluster_id": cluster_id,

        "size": len(imgs),

        "classes": classes,

        "images": imgs

    })

# ============================================================
# Sauvegarde
# ============================================================

save_pickle(

    cluster_list,

    CLUSTERS_FILE

)

# ============================================================
# Statistiques
# ============================================================

total_clusters = len(cluster_list)

duplicate_clusters = sum(

    c["size"] > 1

    for c in cluster_list

)

single_clusters = sum(

    c["size"] == 1

    for c in cluster_list

)

largest_cluster = max(

    c["size"]

    for c in cluster_list

)

duplicated_images = sum(

    c["size"]

    for c in cluster_list

    if c["size"] > 1

)

print()

print(f"Images totales            : {len(images)}")

print(f"Clusters                  : {total_clusters}")

print(f"Clusters de doublons      : {duplicate_clusters}")

print(f"Clusters uniques          : {single_clusters}")

print(f"Images en doublon         : {duplicated_images}")

print(f"Plus grand cluster        : {largest_cluster}")

# ============================================================
# Distribution
# ============================================================

from collections import Counter

sizes = Counter(

    c["size"]

    for c in cluster_list

)

print("\nDistribution :")

for size in sorted(sizes):

    print(

        f"  Taille {size:<2} : {sizes[size]}"

    )

# ============================================================
# Aperçu
# ============================================================

print("\nPremiers clusters :\n")

shown = 0

for cluster in cluster_list:

    if cluster["size"] == 1:
        continue

    shown += 1

    print("-" * 50)

    print(

        f"Cluster {cluster['cluster_id']}"

    )

    print(

        f"Taille : {cluster['size']}"

    )

    print(

        "Classes :",

        ", ".join(cluster["classes"])

    )

    for img in cluster["images"]:

        print(

            f"   {img['class_name']}/{img['filename']}"

        )

    if shown == 10:
        break

print()

print("Cluster enregistré :")

print(CLUSTERS_FILE)