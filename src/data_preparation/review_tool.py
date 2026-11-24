"""
============================================================
Outil de revue manuelle des clusters REVIEW
Projet : Dattier Disease Detection
============================================================

Affiche côte à côte les images de chaque cluster marqué
"REVIEW" dans le rapport de doublons, avec leurs métadonnées,
et permet de choisir laquelle garder. Les autres sont
déplacées vers DUPLICATES_DIR au clic sur "Appliquer".

Usage :
    streamlit run review_tool.py
"""

import shutil
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_preparation.config import CSV_REPORT, DUPLICATES_DIR, REPORTS_DIR

st.set_page_config(page_title="Revue des doublons", layout="wide")

DECISIONS_LOG = REPORTS_DIR / "review_decisions.csv"


# ============================================================
# Chargement des données
# ============================================================

@st.cache_data
def load_review_clusters():

    df = pd.read_csv(CSV_REPORT, encoding="utf-8-sig")

    review = df[df["action"] == "REVIEW"].copy()

    clusters = []

    for cluster_id, group in review.groupby("cluster_id"):

        clusters.append({
            "cluster_id": cluster_id,
            "rows": group.to_dict("records"),
        })

    return clusters


def load_decisions():

    if DECISIONS_LOG.exists():

        return pd.read_csv(DECISIONS_LOG, encoding="utf-8-sig")

    return pd.DataFrame(columns=[
        "cluster_id", "kept_image_id", "kept_filename",
        "moved_image_ids", "status"
    ])


def save_decision(cluster_id, kept_image_id, kept_filename, moved_image_ids, status):

    decisions = load_decisions()

    decisions = decisions[decisions["cluster_id"] != cluster_id]

    new_row = pd.DataFrame([{
        "cluster_id": cluster_id,
        "kept_image_id": kept_image_id,
        "kept_filename": kept_filename,
        "moved_image_ids": ";".join(moved_image_ids),
        "status": status,
    }])

    decisions = pd.concat([decisions, new_row], ignore_index=True)

    decisions.to_csv(DECISIONS_LOG, index=False, encoding="utf-8-sig")


# ============================================================
# Déplacement physique
# ============================================================

def move_others(rows, kept_image_id):

    moved_ids = []

    for row in rows:

        if row["image_id"] == kept_image_id:
            continue

        src = Path(row["path"])

        dest_dir = DUPLICATES_DIR / row["class_name"]

        dest_dir.mkdir(parents=True, exist_ok=True)

        dest = dest_dir / row["filename"]

        if dest.exists():
            dest = dest_dir / f"{dest.stem}__{row['image_id']}{dest.suffix}"

        if src.exists():

            shutil.move(str(src), str(dest))

            moved_ids.append(row["image_id"])

        else:

            st.warning(f"Fichier introuvable, ignoré : {src}")

    return moved_ids


# ============================================================
# Interface
# ============================================================

st.title("Revue manuelle des clusters ambigus (REVIEW)")

clusters = load_review_clusters()
decisions = load_decisions()

decided_ids = set(decisions["cluster_id"]) if not decisions.empty else set()

pending = [c for c in clusters if c["cluster_id"] not in decided_ids]

st.caption(
    f"{len(clusters)} clusters au total · "
    f"{len(decided_ids)} déjà traités · "
    f"{len(pending)} restants"
)

if not pending:
    st.success("Tous les clusters REVIEW ont été traités !")
    st.stop()

if "current_idx" not in st.session_state:
    st.session_state.current_idx = 0

st.session_state.current_idx = min(st.session_state.current_idx, len(pending) - 1)

cluster = pending[st.session_state.current_idx]
rows = cluster["rows"]

st.subheader(f"Cluster {cluster['cluster_id']} — {len(rows)} images ({rows[0]['class_name']})")

cols = st.columns(len(rows))

choice_key = f"choice_{cluster['cluster_id']}"

for i, (col, row) in enumerate(zip(cols, rows)):

    with col:

        img_path = Path(row["path"])

        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
        else:
            st.error("Image introuvable")

        st.markdown(f"**{row['filename']}**")

        st.text(
            f"Résolution : {row['width']}x{row['height']}\n"
            f"Netteté    : {row['sharpness']}\n"
            f"Poids      : {row['filesize']} o\n"
            f"Format     : {row['format']}\n"
            f"Score      : {row['quality_score']}"
        )

selected_filename = st.radio(
    "Quelle image garder ?",
    options=[row["filename"] for row in rows],
    key=choice_key,
)

col_a, col_b, col_c = st.columns(3)

with col_a:

    if st.button("✅ Appliquer ce choix (déplace les autres)", type="primary"):

        kept_row = next(r for r in rows if r["filename"] == selected_filename)

        moved_ids = move_others(rows, kept_row["image_id"])

        save_decision(
            cluster["cluster_id"],
            kept_row["image_id"],
            kept_row["filename"],
            moved_ids,
            "applied",
        )

        st.success(f"Fait — {len(moved_ids)} image(s) déplacée(s).")

        st.session_state.current_idx = min(
            st.session_state.current_idx, max(0, len(pending) - 2)
        )

        st.rerun()

with col_b:

    if st.button("⏭️ Garder les deux / passer (aucun déplacement)"):

        save_decision(
            cluster["cluster_id"], "", "", [], "kept_both"
        )

        st.session_state.current_idx = min(
            st.session_state.current_idx, max(0, len(pending) - 2)
        )

        st.rerun()

with col_c:

    if st.button("⏮️ Précédent") and st.session_state.current_idx > 0:

        st.session_state.current_idx -= 1

        st.rerun()

st.progress((len(decided_ids)) / len(clusters))