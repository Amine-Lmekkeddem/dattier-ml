"""
Script de diagnostic : état de la déduplication / review manuelle
-------------------------------------------------------------------
Objectif : savoir combien de paires REVIEW ont été traitées vs en attente.

Usage :
    python check_review_status.py

Placer ce script au même niveau que tes fichiers pkl/csv, ou adapter
les chemins ci-dessous (variables *_PATH).
"""

import pandas as pd
import pickle
import os

# ------------------------------------------------------------------
# 1. Chemins - à adapter si besoin
# ------------------------------------------------------------------
REPORT_CSV_PATH = "reports/duplicates_report.csv"
CLUSTERS_PKL_PATH = "reports/duplicate_clusters.pkl"
# Si review_tool.py écrit un fichier séparé pour les décisions,
# indique son nom ici (sinon laisse None) :
REVIEW_DECISIONS_PATH = None  # ex: "review_decisions.csv"


def inspect_csv(path):
    if not os.path.exists(path):
        print(f"[ABSENT] {path} introuvable dans le dossier courant.")
        return None
    df = pd.read_csv(path)
    print(f"\n=== Inspection de {path} ===")
    print(f"Nombre de lignes : {len(df)}")
    print(f"Colonnes : {list(df.columns)}")
    print("\nAperçu (5 premières lignes) :")
    print(df.head())
    return df


def inspect_pkl(path):
    if not os.path.exists(path):
        print(f"[ABSENT] {path} introuvable dans le dossier courant.")
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    print(f"\n=== Inspection de {path} ===")
    print(f"Type : {type(data)}")
    if isinstance(data, (list, dict)):
        print(f"Taille : {len(data)}")
        if isinstance(data, list) and len(data) > 0:
            print(f"Exemple d'élément : {data[0]}")
        elif isinstance(data, dict):
            first_key = next(iter(data))
            print(f"Exemple de clé/valeur : {first_key} -> {data[first_key]}")
    return data


def count_statuses(df):
    """
    Cherche une colonne de statut probable (status / decision / action)
    et compte les occurrences, notamment KEEP / MOVE / REVIEW / pending.
    """
    if df is None:
        return

    candidate_cols = [c for c in df.columns if c.lower() in
                       ("status", "decision", "action", "label", "resolution")]

    if not candidate_cols:
        print("\n[ATTENTION] Aucune colonne évidente de statut trouvée "
              "(cherché parmi: status, decision, action, label, resolution).")
        print("Colonnes disponibles :", list(df.columns))
        print("=> Regarde manuellement quelle colonne indique KEEP/MOVE/REVIEW.")
        return

    for col in candidate_cols:
        print(f"\n--- Répartition de la colonne '{col}' ---")
        print(df[col].value_counts(dropna=False))

        # Cas spécifique : voir si des REVIEW n'ont pas de décision
        review_mask = df[col].astype(str).str.upper() == "REVIEW"
        n_review = review_mask.sum()
        if n_review > 0:
            print(f"\n=> {n_review} lignes encore marquées 'REVIEW' "
                  f"dans la colonne '{col}'.")
            # Si une colonne de décision finale existe séparément
            other_decision_cols = [c for c in df.columns
                                    if c != col and "decision" in c.lower()]
            if other_decision_cols:
                for dc in other_decision_cols:
                    pending = df.loc[review_mask, dc].isna().sum()
                    print(f"   Parmi elles, {pending} n'ont pas de valeur "
                          f"dans la colonne '{dc}' (probablement en attente).")
        else:
            print(f"\n=> Aucune ligne 'REVIEW' restante dans '{col}' "
                  f"(soit tout est tranché, soit ce n'est pas la bonne colonne).")


if __name__ == "__main__":
    print("Diagnostic de l'état de la déduplication\n" + "=" * 45)

    df_report = inspect_csv(REPORT_CSV_PATH)
    count_statuses(df_report)

    inspect_pkl(CLUSTERS_PKL_PATH)

    if REVIEW_DECISIONS_PATH:
        df_decisions = inspect_csv(REVIEW_DECISIONS_PATH)

    print("\n" + "=" * 45)
    print("Diagnostic terminé. Si la colonne de statut n'a pas été "
          "détectée automatiquement, regarde l'aperçu ci-dessus et "
          "dis-moi le nom exact de la colonne à utiliser.")