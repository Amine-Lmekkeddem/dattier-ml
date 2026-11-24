"""Restaure dans data/splits/test les images prévues par le plan de split mais absentes.
Refuse de copier une image déjà présente dans train ou val (risque de fuite de données).
Usage : python scripts/restore_test_images.py          (simulation)
        python scripts/restore_test_images.py --apply  (copie réelle)
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

apply = "--apply" in sys.argv

plans = sorted(Path("data/reports").glob("split_plan_*.csv"))
plan = pd.read_csv(plans[-1])
test_plan = plan[plan["split"] == "test"]

to_restore, blocked = [], []
for _, row in test_plan.iterrows():
    cls, name = row["classe"], Path(row["path"]).name
    dest = Path("data/splits/test") / cls / name
    if dest.exists():
        continue
    elsewhere = [s for s in ("train", "val") if (Path("data/splits") / s / cls / name).exists()]
    source = Path("data/processed") / cls / name
    if elsewhere:
        blocked.append((cls, name, elsewhere))
    elif source.exists():
        to_restore.append((source, dest))

print(f"À restaurer : {len(to_restore)}")
for src, dest in to_restore:
    print(f"  {dest.parent.name}/{dest.name}")
print(f"Bloquées (déjà dans train/val, risque de fuite) : {len(blocked)}")
for cls, name, where in blocked:
    print(f"  {cls}/{name} -> déjà dans {where}")

if apply and not blocked:
    for src, dest in to_restore:
        shutil.copy2(src, dest)
    print(f"\n{len(to_restore)} images copiées dans data/splits/test.")
elif apply and blocked:
    print("\nAucune copie effectuée : des images sont en conflit, à examiner d'abord.")
else:
    print("\nSimulation uniquement. Relance avec --apply pour copier.")