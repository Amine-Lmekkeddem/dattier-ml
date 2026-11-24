"""Diagnostic : quels critères de qualité rejettent les vraies images, par classe."""
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

sys.path.insert(0, "src")
from utils.image_quality import check_image_quality

with open("models/quality_thresholds.pkl", "rb") as f:
    thresholds = pickle.load(f)

# Mots-clés qui identifient chaque critère dans les messages d'alerte
criteria = {
    "floue": "floue",
    "trop_sombre": "trop sombre",
    "surexposee": "Image surexposée",
    "zones_ombre": "Zones d'ombre",
    "zones_surexp": "Zones de surexposition",
}
core_criteria = ("floue", "trop_sombre", "surexposee")  # netteté + luminosité moyenne

total = Counter()
rejected = Counter()
rejected_core = Counter()
by_criterion = defaultdict(Counter)

split = sys.argv[1] if len(sys.argv) > 1 else "val"
test_dir = Path("data/splits") / split

for class_dir in sorted(test_dir.iterdir()):
    if not class_dir.is_dir():
        continue
    cls = class_dir.name
    for f in class_dir.iterdir():
        issues = check_image_quality(Image.open(f).convert("RGB"), thresholds, check_zones=True)["issues"]
        total[cls] += 1
        flags = {name: any(kw in i for i in issues) for name, kw in criteria.items()}
        if issues:
            rejected[cls] += 1
        if any(flags[c] for c in core_criteria):
            rejected_core[cls] += 1
        for name, on in flags.items():
            if on:
                by_criterion[cls][name] += 1

print(f"{'classe':24s} {'n':>4s} {'rejet':>6s} {'rejet sans zones':>17s} | "
      + " ".join(f"{k:>12s}" for k in criteria))
for cls in sorted(total):
    row = " ".join(f"{by_criterion[cls][k]:12d}" for k in criteria)
    print(f"{cls:24s} {total[cls]:4d} {rejected[cls]:6d} {rejected_core[cls]:17d} | {row}")

n = sum(total.values())
print(f"\nTOTAL : {n} images, {sum(rejected.values())} rejetées avec les 5 critères, "
      f"{sum(rejected_core.values())} avec seulement netteté + luminosité moyenne")