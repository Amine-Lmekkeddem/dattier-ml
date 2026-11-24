"""Compare data/splits/test avec le plan de split : liste les fichiers manquants."""
import sys
from pathlib import Path

import pandas as pd

plans = sorted(Path("data/reports").glob("split_plan_*.csv"))
if not plans:
    sys.exit("Aucun split_plan_*.csv trouvé dans data/reports")
plan = pd.read_csv(plans[-1])
print("Plan utilisé :", plans[-1].name)

test_plan = plan[plan["split"] == "test"]
print("Images test dans le plan :", len(test_plan))

missing = []
for _, row in test_plan.iterrows():
    name = Path(row["path"]).name
    if not (Path("data/splits/test") / row["classe"] / name).exists():
        in_processed = (Path("data/processed") / row["classe"] / name).exists()
        missing.append((row["classe"], name, in_processed))

print("Manquantes dans data/splits/test :", len(missing))
for cls, name, restorable in missing:
    print(f"  {cls}/{name}  (présente dans processed : {restorable})")

planned = {(r["classe"], Path(r["path"]).name) for _, r in test_plan.iterrows()}
extra = [
    (d.name, f.name)
    for d in Path("data/splits/test").iterdir() if d.is_dir()
    for f in d.iterdir() if (d.name, f.name) not in planned
]
print("Présentes dans test mais hors plan :", len(extra))