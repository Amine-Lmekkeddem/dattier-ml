"""
============================================================
Application du rapport de doublons
Projet : Dattier Disease Detection
============================================================

Déplace physiquement les images marquées "MOVE" dans le CSV
vers DUPLICATES_DIR, en conservant la sous-arborescence
class_name/filename pour permettre une restauration facile.

Les images marquées "REVIEW" ne sont JAMAIS touchées.

Usage :
    python apply_duplicate_report.py            # dry-run (rien n'est déplacé)
    python apply_duplicate_report.py --apply     # exécute réellement les déplacements
"""

import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path

from config import (
    CSV_REPORT,
    DUPLICATES_DIR,
    REPORTS_DIR,
)


def load_move_rows(csv_path: Path):

    rows = []

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:

        reader = csv.DictReader(f)

        for row in reader:

            if row["action"] == "MOVE":
                rows.append(row)

    return rows


def main():

    parser = argparse.ArgumentParser(
        description="Applique les décisions MOVE du rapport de doublons."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Exécute réellement les déplacements (sinon dry-run).",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Application du rapport de doublons")
    print("=" * 60)

    csv_path = Path(CSV_REPORT)

    if not csv_path.exists():
        print(f"\n[ERREUR] Rapport introuvable : {csv_path}")
        return

    move_rows = load_move_rows(csv_path)

    print(f"\nLignes MOVE trouvées dans le rapport : {len(move_rows)}")

    if not args.apply:
        print(
            "\n*** MODE DRY-RUN — aucun fichier ne sera déplacé. ***\n"
            "    Relance avec --apply pour exécuter réellement.\n"
        )

    DUPLICATES_DIR.mkdir(parents=True, exist_ok=True)

    log_rows = []

    n_ok = 0
    n_missing = 0
    n_error = 0

    for row in move_rows:

        src = Path(row["path"])

        class_name = row["class_name"]

        filename = row["filename"]

        dest_dir = DUPLICATES_DIR / class_name

        dest = dest_dir / filename

        if not src.exists():

            print(f"[MANQUANT] Source introuvable, ignoré : {src}")

            n_missing += 1

            continue

        # Évite d'écraser un fichier existant si deux images
        # de classes différentes portaient le même nom.
        if dest.exists():

            dest = dest_dir / f"{dest.stem}__{row['image_id']}{dest.suffix}"

        if args.apply:

            try:

                dest_dir.mkdir(parents=True, exist_ok=True)

                shutil.move(str(src), str(dest))

                n_ok += 1

            except Exception as e:

                print(f"[ERREUR] Échec du déplacement {src} -> {dest} : {e}")

                n_error += 1

                continue

        else:

            print(f"[DRY-RUN] {src}  -->  {dest}")

            n_ok += 1

        log_rows.append({

            "cluster_id": row["cluster_id"],

            "image_id": row["image_id"],

            "class_name": class_name,

            "filename": filename,

            "source_path": str(src),

            "dest_path": str(dest),

            "reason": row["reason"],

            "applied": args.apply,

        })

    # --------------------------------------------------------
    # Log
    # --------------------------------------------------------

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    mode = "applied" if args.apply else "dryrun"

    log_path = REPORTS_DIR / f"move_log_{mode}_{timestamp}.csv"

    if log_rows:

        with open(log_path, "w", encoding="utf-8-sig", newline="") as f:

            writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())

            writer.writeheader()

            writer.writerows(log_rows)

    # --------------------------------------------------------
    # Résumé
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("RÉSUMÉ")
    print("=" * 60)

    print(f"Total lignes MOVE            : {len(move_rows)}")
    print(f"Traitées avec succès         : {n_ok}")
    print(f"Sources manquantes (ignoré)  : {n_missing}")
    print(f"Erreurs                      : {n_error}")
    print(f"\nLog détaillé : {log_path}")

    if not args.apply:
        print(
            "\nAucun fichier n'a été déplacé (dry-run). "
            "Relance avec --apply pour exécuter réellement."
        )

    print("=" * 60)


if __name__ == "__main__":
    main()