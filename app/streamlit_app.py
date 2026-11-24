"""
streamlit_app.py — Interface de démonstration pour Dattier Disease Detection

Fonctionnalités :
- Upload d'une image ou de plusieurs images
- Vérification de la qualité de l'image
- Détection OOD (Out-Of-Distribution)
- Classification avec ResNet18
- Calibration de la confiance (temperature scaling)
- Visualisation Grad-CAM
- Analyse par lot
- Export CSV
"""

import sys
import pickle
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image


# ======================================================================
# 1. RÉSOLUTION DES CHEMINS
# ======================================================================

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ======================================================================
# 2. IMPORTS DU PROJET
# ======================================================================

from data.preprocessing import get_val_test_transform
from models.transfer_learning import create_model
from utils.visualization import GradCAM, denormalize_image
from utils.ood_detection import detect_ood_combined
from utils.image_quality import check_image_quality
# ===== AJOUT CALIBRATION ===== : import de l'application de la température
from utils.calibration import apply_temperature


# ======================================================================
# 3. CONFIGURATION
# ======================================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "black_scorch",
    "fusarium_wilt_bayoud",
    "healthy",
    "leaf_spots",
    "magnesium_deficiency",
    "manganese_deficiency",
    "parlatoria_blanca",
    "potassium_deficiency",
    "rachis_blight",
]


# ======================================================================
# 4. CHEMINS DES MODÈLES
# ======================================================================

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pt"

OOD_REFERENCE_PATH = (
    PROJECT_ROOT / "models" / "ood_reference.pt"
)

QUALITY_THRESHOLDS_PATH = (
    PROJECT_ROOT / "models" / "quality_thresholds.pkl"
)

# ===== AJOUT CALIBRATION ===== : chemin vers la température sauvegardée (notebook 07)
TEMPERATURE_PATH = (
    PROJECT_ROOT / "models" / "temperature.json"
)


# ======================================================================
# 5. CONFIGURATION STREAMLIT
# ======================================================================

st.set_page_config(
    page_title="Dattier Disease Detection",
    page_icon="🌴",
    layout="wide",
)


# ======================================================================
# 6. CHARGEMENT DU MODÈLE
# ======================================================================

@st.cache_resource
def load_model():
    """
    Charge le modèle ResNet18 entraîné.
    Le modèle est chargé une seule fois grâce au cache Streamlit.
    """

    model = create_model(
        num_classes=len(CLASS_NAMES),
        pretrained=False,
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)

    model.eval()

    return model


# ======================================================================
# 7. CHARGEMENT DES RÉFÉRENCES OOD
# ======================================================================

@st.cache_resource
def load_ood_reference():
    """
    Charge les références utilisées par le détecteur OOD.
    """

    ood_ref = torch.load(
        OOD_REFERENCE_PATH,
        map_location=DEVICE,
    )

    return ood_ref


# ======================================================================
# 8. CHARGEMENT DES SEUILS DE QUALITÉ
# ======================================================================

@st.cache_resource
def load_quality_thresholds():
    """
    Charge les seuils de qualité sauvegardés
    dans quality_thresholds.pkl.
    """

    with open(
        QUALITY_THRESHOLDS_PATH,
        "rb",
    ) as f:
        thresholds = pickle.load(f)

    return thresholds


# ======================================================================
# 8bis. CHARGEMENT DE LA TEMPÉRATURE (CALIBRATION)
# ======================================================================

# ===== AJOUT CALIBRATION ===== : chargement de la température, mise en cache
@st.cache_resource
def load_temperature():
    """
    Charge la température apprise (temperature scaling) sauvegardée
    dans temperature.json, utilisée pour calibrer la confiance affichée.
    """

    with open(
        TEMPERATURE_PATH,
        "r",
    ) as f:
        data = json.load(f)

    return data["temperature"]


# ======================================================================
# 9. CHARGEMENT DES RESSOURCES
# ======================================================================

model = load_model()

ood_ref = load_ood_reference()

quality_thresholds = load_quality_thresholds()

# ===== AJOUT CALIBRATION ===== : chargement de la température au démarrage
temperature = load_temperature()


# ======================================================================
# 10. FONCTION : PRÉDICTION
# ======================================================================

def predict_image(image, model, temperature):
    """
    Effectue le preprocessing et la classification
    d'une image, avec calibration de la confiance
    (temperature scaling).

    Retourne :
    - input_tensor
    - probabilities (calibrées)
    - predicted_idx
    - predicted_class
    - confidence (calibrée)
    """

    transform = get_val_test_transform()

    input_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        logits = model(input_tensor)

        # ===== AJOUT CALIBRATION ===== : probabilités calibrées (température)
        # au lieu du softmax brut. La prédiction (argmax) reste identique,
        # seule l'honnêteté du score de confiance affiché est ajustée.
        probabilities = (
            apply_temperature(logits, temperature)
            .squeeze(0)
            .cpu()
            .numpy()
        )

    predicted_idx = int(
        probabilities.argmax()
    )

    predicted_class = CLASS_NAMES[
        predicted_idx
    ]

    confidence = float(
        probabilities[predicted_idx]
    )

    return (
        input_tensor,
        probabilities,
        predicted_idx,
        predicted_class,
        confidence,
    )


# ======================================================================
# 11. FONCTION : DÉTECTION OOD
# ======================================================================

def run_ood_detection(
    model,
    input_tensor,
    ood_ref,
):
    """
    Effectue la détection OOD.
    """

    result = detect_ood_combined(
        model,
        input_tensor.squeeze(0),
        ood_ref["centroids_reduced"],
        ood_ref["thresholds_reduced"],
        ood_ref["inv_covariance"],
        ood_ref["pca"],
        ood_ref["msp_threshold"],
        DEVICE,
        CLASS_NAMES,
    )

    return result


# ======================================================================
# 12. FONCTION : GRAD-CAM
# ======================================================================

def generate_gradcam(
    model,
    input_tensor,
    predicted_idx,
):
    """
    Génère une visualisation Grad-CAM
    pour la classe prédite.
    """

    target_layer = model.layer4[-1]

    gradcam = GradCAM(
        model,
        target_layer,
    )

    heatmap, _ = gradcam.generate(
        input_tensor,
        target_class=predicted_idx,
    )

    # --------------------------------------------------------------
    # Reconstruction de l'image originale
    # --------------------------------------------------------------

    image_tensor = input_tensor.squeeze(0)

    image_np = denormalize_image(
        image_tensor
    )

    # --------------------------------------------------------------
    # Resize de la heatmap
    # --------------------------------------------------------------

    heatmap_resized = cv2.resize(
        heatmap,
        (
            image_np.shape[1],
            image_np.shape[0],
        ),
    )

    # --------------------------------------------------------------
    # Colorisation
    # --------------------------------------------------------------

    heatmap_colored = (
        plt.cm.jet(heatmap_resized)[:, :, :3]
    )

    # --------------------------------------------------------------
    # Overlay
    # --------------------------------------------------------------

    overlay = np.clip(
        0.5 * image_np
        + 0.5 * heatmap_colored,
        0,
        1,
    )

    return (
        image_np,
        heatmap_resized,
        overlay,
    )


# ======================================================================
# 13. TITRE DE L'APPLICATION
# ======================================================================

st.title(
    "🌴 Détection de maladies du palmier dattier"
)

st.markdown(
    """
    Uploadez une ou plusieurs images de palmes pour détecter
    automatiquement une maladie ou une carence.

    Le système vérifie successivement :

    **Qualité de l'image → Détection OOD → Classification (confiance calibrée) → Grad-CAM**
    """
)


# ======================================================================
# 14. INFORMATIONS TECHNIQUES
# ======================================================================

with st.expander("ℹ️ Informations sur le système"):

    st.write(
        f"**Device utilisé :** `{DEVICE}`"
    )

    st.write(
        "**Architecture :** ResNet18"
    )

    st.write(
        f"**Nombre de classes :** {len(CLASS_NAMES)}"
    )

    st.write(
        "**Détection OOD :** activée"
    )

    st.write(
        "**Contrôle qualité image :** activé"
    )

    # ===== AJOUT CALIBRATION ===== : information sur la calibration active
    st.write(
        f"**Calibration de confiance :** activée (température = {temperature:.3f})"
    )

    st.write(
        "**Grad-CAM :** activé"
    )


# ======================================================================
# 15. ANALYSE D'UNE IMAGE
# ======================================================================

st.header(
    "📷 Analyse d'une image"
)


uploaded_file = st.file_uploader(
    "Choisissez une image de palme",
    type=[
        "jpg",
        "jpeg",
        "png",
        "jfif",
        "webp",
    ],
    key="single_upload",
)


if uploaded_file is not None:

    # ------------------------------------------------------------------
    # Lecture de l'image
    # ------------------------------------------------------------------

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    col1, col2 = st.columns(
        [1, 1]
    )

    # ------------------------------------------------------------------
    # Affichage de l'image originale
    # ------------------------------------------------------------------

    with col1:

        st.image(
            image,
            caption="Image uploadée",
            use_container_width=True,
        )

    # ==================================================================
    # ÉTAPE 1 — CONTRÔLE DE QUALITÉ
    # ==================================================================

    st.subheader(
        "1️⃣ Vérification de la qualité de l'image"
    )

    quality_result = check_image_quality(
        image,
        quality_thresholds,
    )

    if quality_result["has_quality_issue"]:

        st.error(
            "❌ **Image rejetée à cause de sa qualité.**"
        )

        st.warning(
            "L'image ne présente pas des conditions "
            "suffisantes pour effectuer un diagnostic fiable."
        )

        if quality_result["issues"]:

            st.markdown(
                "**Problèmes détectés :**"
            )

            for issue in quality_result["issues"]:

                st.markdown(
                    f"- {issue}"
                )

        st.info(
            "📸 Veuillez reprendre la photo avec "
            "une meilleure netteté, luminosité et résolution."
        )

        # --------------------------------------------------------------
        # IMPORTANT :
        # On arrête ici.
        # Pas de OOD.
        # Pas de classification.
        # Pas de Grad-CAM.
        # --------------------------------------------------------------

        st.stop()

    else:

        st.success(
            "✅ **Qualité de l'image acceptable.**"
        )

    # ==================================================================
    # ÉTAPE 2 — PREPROCESSING + PRÉDICTION (avec confiance calibrée)
    # ==================================================================

    (
        input_tensor,
        probabilities,
        predicted_idx,
        predicted_class,
        confidence,
    ) = predict_image(
        image,
        model,
        temperature,  # ===== AJOUT CALIBRATION ===== : passage de la température
    )

    # ==================================================================
    # ÉTAPE 3 — OOD DETECTION
    # ==================================================================

    st.subheader(
        "2️⃣ Vérification OOD"
    )

    ood_result = run_ood_detection(
        model,
        input_tensor,
        ood_ref,
    )

    # ==================================================================
    # SI IMAGE OOD
    # ==================================================================

    if ood_result["is_ood"]:

        with col2:

            st.subheader(
                "Résultat"
            )

            st.error(
                """
                ⚠️ **Image non reconnue comme un
                palmier dattier.**
                """
            )

            st.write(
                """
                Cette image ne correspond pas suffisamment
                au profil visuel attendu par le système.
                """
            )

            st.info(
                """
                Vérifiez qu'il s'agit bien d'une photo
                de feuille/palme de palmier dattier.
                """
            )

            st.caption(
                f"Diagnostic technique : "
                f"confiance OOD = "
                f"{ood_result['confidence'] * 100:.1f}%"
            )

            st.caption(
                f"Ratio de distance = "
                f"{ood_result['distance_ratio']:.2f}"
            )

        st.stop()

    # ==================================================================
    # SI IMAGE ACCEPTÉE PAR OOD
    # ==================================================================

    st.success(
        "✅ Image reconnue comme appartenant "
        "au domaine attendu."
    )

    # ==================================================================
    # ÉTAPE 4 — RÉSULTAT DE CLASSIFICATION
    # ==================================================================

    with col2:

        st.subheader(
            "3️⃣ Résultat de la prédiction"
        )

        if predicted_class == "healthy":

            st.success(
                f"✅ **{predicted_class}** "
                f"({confidence * 100:.1f}% de confiance)"
            )

        else:

            st.warning(
                f"⚠️ **{predicted_class}** "
                f"({confidence * 100:.1f}% de confiance)"
            )

        # --------------------------------------------------------------
        # Probabilités (calibrées)
        # --------------------------------------------------------------

        st.markdown(
            "**Probabilités par classe (calibrées) :**"
        )

        sorted_indices = (
            probabilities.argsort()[::-1]
        )

        for idx in sorted_indices:

            st.progress(
                float(probabilities[idx]),
                text=(
                    f"{CLASS_NAMES[idx]} — "
                    f"{probabilities[idx] * 100:.1f}%"
                ),
            )

    # ==================================================================
    # ÉTAPE 5 — GRAD-CAM
    # ==================================================================

    st.subheader(
        "4️⃣ Zone d'analyse du modèle (Grad-CAM)"
    )

    (
        image_np,
        heatmap,
        overlay,
    ) = generate_gradcam(
        model,
        input_tensor,
        predicted_idx,
    )

    col3, col4 = st.columns(
        [1, 1]
    )

    with col3:

        st.image(
            image_np,
            caption="Image analysée",
            use_container_width=True,
        )

    with col4:

        st.image(
            overlay,
            caption=(
                f"Zone d'attention pour : "
                f"{predicted_class}"
            ),
            use_container_width=True,
        )

    st.caption(
        """
        🔴 Zones rouges : régions ayant le plus
        influencé la prédiction du modèle.

        🔵 Zones bleues : régions ayant eu
        une influence faible ou faible contribution
        à la prédiction.
        """
    )


# ======================================================================
# 16. ANALYSE PAR LOT
# ======================================================================

st.header(
    "📁 Analyse par lot (plusieurs images)"
)


uploaded_files = st.file_uploader(
    "Choisissez plusieurs images de palmes",
    type=[
        "jpg",
        "jpeg",
        "png",
        "jfif",
        "webp",
    ],
    accept_multiple_files=True,
    key="batch_upload",
)


if uploaded_files:

    st.subheader(
        "Analyse des images"
    )

    results = []

    transform = get_val_test_transform()

    progress_bar = st.progress(
        0,
        text="Analyse en cours...",
    )

    # ==================================================================
    # BOUCLE SUR LES IMAGES
    # ==================================================================

    for i, file in enumerate(
        uploaded_files
    ):

        image = Image.open(
            file
        ).convert("RGB")

        # --------------------------------------------------------------
        # Valeurs par défaut
        # --------------------------------------------------------------

        status = ""
        prediction = ""
        confidence_value = None
        quality_issues = []

        # ==============================================================
        # ÉTAPE 1 — QUALITY CHECK
        # ==============================================================

        quality_result = check_image_quality(
            image,
            quality_thresholds,
        )

        if quality_result["has_quality_issue"]:

            quality_issues = (
                quality_result["issues"]
            )

            results.append(
                {
                    "Fichier": file.name,
                    "Prédiction": "Non analysée",
                    "Confiance (%)": None,
                    "Statut": "Qualité insuffisante",
                    "Problèmes qualité": " | ".join(
                        quality_issues
                    ),
                }
            )

            progress_bar.progress(
                (i + 1) / len(uploaded_files),
                text=(
                    f"Analyse en cours... "
                    f"{i + 1}/{len(uploaded_files)}"
                ),
            )

            continue

        # ==============================================================
        # ÉTAPE 2 — PREPROCESSING
        # ==============================================================

        input_tensor = (
            transform(image)
            .unsqueeze(0)
            .to(DEVICE)
        )

        # ==============================================================
        # ÉTAPE 3 — CLASSIFICATION (avec confiance calibrée)
        # ==============================================================

        with torch.no_grad():

            logits = model(
                input_tensor
            )

            # ===== AJOUT CALIBRATION ===== : probabilités calibrées,
            # comme en mode image unique
            probabilities = (
                apply_temperature(logits, temperature)
                .squeeze(0)
                .cpu()
                .numpy()
            )

        predicted_idx = int(
            probabilities.argmax()
        )

        predicted_class = CLASS_NAMES[
            predicted_idx
        ]

        confidence_value = (
            float(
                probabilities[
                    predicted_idx
                ]
            )
            * 100
        )

        # ==============================================================
        # ÉTAPE 4 — OOD
        # ==============================================================

        ood_result = run_ood_detection(
            model,
            input_tensor,
            ood_ref,
        )

        # ==============================================================
        # IMAGE OOD
        # ==============================================================

        if ood_result["is_ood"]:

            results.append(
                {
                    "Fichier": file.name,
                    "Prédiction": (
                        "Non reconnu "
                        "(pas un palmier)"
                    ),
                    "Confiance (%)": round(
                        confidence_value,
                        1,
                    ),
                    "Statut": "Image rejetée",
                    "Problèmes qualité": "",
                }
            )

        # ==============================================================
        # IMAGE ACCEPTÉE
        # ==============================================================

        else:

            if predicted_class == "healthy":

                status = "Sain"

            else:

                status = "Maladie détectée"

            results.append(
                {
                    "Fichier": file.name,
                    "Prédiction": predicted_class,
                    "Confiance (%)": round(
                        confidence_value,
                        1,
                    ),
                    "Statut": status,
                    "Problèmes qualité": "",
                }
            )

        # --------------------------------------------------------------
        # Progression
        # --------------------------------------------------------------

        progress_bar.progress(
            (i + 1) / len(uploaded_files),
            text=(
                f"Analyse en cours... "
                f"{i + 1}/{len(uploaded_files)}"
            ),
        )

    # ==================================================================
    # FIN DE LA PROGRESSION
    # ==================================================================

    progress_bar.empty()

    # ==================================================================
    # DATAFRAME
    # ==================================================================

    results_df = pd.DataFrame(
        results
    )

    # ==================================================================
    # RÉSUMÉ
    # ==================================================================

    n_sain = (
        results_df["Statut"] == "Sain"
    ).sum()

    n_malade = (
        results_df["Statut"]
        == "Maladie détectée"
    ).sum()

    n_rejete_ood = (
        results_df["Statut"]
        == "Image rejetée"
    ).sum()

    n_rejete_quality = (
        results_df["Statut"]
        == "Qualité insuffisante"
    ).sum()

    # ==================================================================
    # MÉTRIQUES
    # ==================================================================

    col5, col6, col7, col8, col9 = (
        st.columns(5)
    )

    col5.metric(
        "Images analysées",
        len(results_df),
    )

    col6.metric(
        "Saines",
        n_sain,
    )

    col7.metric(
        "Maladies détectées",
        n_malade,
    )

    col8.metric(
        "Rejetées OOD",
        n_rejete_ood,
    )

    col9.metric(
        "Qualité insuffisante",
        n_rejete_quality,
    )

    # ==================================================================
    # TABLEAU
    # ==================================================================

    st.subheader(
        "Résultats détaillés"
    )

    st.dataframe(
        results_df,
        use_container_width=True,
    )

    # ==================================================================
    # EXPORT CSV
    # ==================================================================

    csv_data = results_df.to_csv(
        index=False,
        encoding="utf-8-sig",
    )

    st.download_button(
        label=(
            "📥 Télécharger les résultats (CSV)"
        ),
        data=csv_data,
        file_name=(
            "resultats_diagnostic_dattier.csv"
        ),
        mime="text/csv",
    )