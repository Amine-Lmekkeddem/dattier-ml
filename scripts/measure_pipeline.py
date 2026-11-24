"""Mesure le comportement global du pipeline sur le test set."""
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, "src")
from inference.pipeline import DattierPipeline

pipe = DattierPipeline("models")
test_dir = Path("data/splits/test")

status_counts = Counter()
total_by_class = Counter()
rejected_by_class = Counter()
accepted = 0
correct = 0

for class_dir in sorted(test_dir.iterdir()):
    if not class_dir.is_dir():
        continue
    for f in class_dir.iterdir():
        total_by_class[class_dir.name] += 1
        r = pipe.predict(Image.open(f))
        status_counts[r.status] += 1
        if r.status != "ok":
            rejected_by_class[class_dir.name] += 1
        else:
            accepted += 1
            if r.predicted_class == class_dir.name:
                correct += 1

n = sum(status_counts.values())
print(f"\nImages testées : {n}")
for status in ("ok", "quality_rejected", "ood_rejected"):
    print(f"  {status:18s}: {status_counts[status]:4d} ({status_counts[status] / n * 100:.1f}%)")

print(f"\nAccuracy sur les images acceptées : {correct}/{accepted} ({correct / accepted * 100:.1f}%)")

print("\nTaux de rejet par classe :")
for cls in sorted(total_by_class):
    rate = rejected_by_class[cls] / total_by_class[cls] * 100
    print(f"  {cls:24s}: {rejected_by_class[cls]:3d}/{total_by_class[cls]:3d} ({rate:.1f}%)")