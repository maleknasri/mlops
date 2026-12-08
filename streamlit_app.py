import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

# (nom du champ dans l'API, valeur par défaut, valeur maximale)
FEATURES = [
    ("mean_radius", 14.13, 30.0),
    ("mean_texture", 19.29, 40.0),
    ("mean_perimeter", 91.97, 200.0),
    ("mean_area", 654.89, 2600.0),
    ("mean_smoothness", 0.0964, 0.2),
    ("mean_compactness", 0.1043, 0.4),
    ("mean_concavity", 0.0888, 0.5),
    ("mean_concave_points", 0.0489, 0.25),
    ("mean_symmetry", 0.1812, 0.35),
    ("mean_fractal_dimension", 0.0628, 0.1),
    ("radius_error", 0.4052, 3.0),
    ("texture_error", 1.2169, 5.0),
    ("perimeter_error", 2.866, 22.0),
    ("area_error", 40.34, 550.0),
    ("smoothness_error", 0.00704, 0.04),
    ("compactness_error", 0.02548, 0.14),
    ("concavity_error", 0.03189, 0.4),
    ("concave_points_error", 0.01180, 0.06),
    ("symmetry_error", 0.02054, 0.08),
    ("fractal_dimension_error", 0.003795, 0.03),
    ("worst_radius", 16.27, 37.0),
    ("worst_texture", 25.68, 50.0),
    ("worst_perimeter", 107.26, 260.0),
    ("worst_area", 880.58, 4300.0),
    ("worst_smoothness", 0.1324, 0.23),
    ("worst_compactness", 0.2543, 1.1),
    ("worst_concavity", 0.2722, 1.3),
    ("worst_concave_points", 0.1146, 0.3),
    ("worst_symmetry", 0.2901, 0.7),
    ("worst_fractal_dimension", 0.08395, 0.21),
]

# Dans le jeu de données sklearn : 0 = maligne, 1 = bénigne
LABELS = {0: "Tumeur maligne", 1: "Tumeur bénigne"}

st.set_page_config(page_title="Diagnostic tumeur du sein", page_icon="🩺")

# ---------- Barre latérale : état de l'API ----------
st.sidebar.header("État de l'API")


def api_est_joignable():
    for route in ("/health", "/docs"):
        try:
            r = requests.get(f"{API_URL}{route}", timeout=3)
            if r.status_code == 200:
                return True
        except requests.exceptions.RequestException:
            return False
    return False


if api_est_joignable():
    st.sidebar.success("🟢 API joignable")
else:
    st.sidebar.error("🔴 API injoignable")

# ---------- Titre ----------
st.title("🩺 Diagnostic de tumeur du sein")
st.write(
    "Renseignez les 30 mesures puis lancez la prédiction. "
    "Les valeurs par défaut sont les moyennes du jeu de données."
)

# ---------- Formulaire ----------
with st.form("formulaire_prediction"):
    colonnes = st.columns(3)
    valeurs = {}
    for i, (nom, defaut, maxi) in enumerate(FEATURES):
        valeurs[nom] = colonnes[i % 3].number_input(
            nom.replace("_", " ").capitalize(),
            min_value=0.0,
            max_value=maxi,
            value=defaut,
            format="%.5f",
        )
    envoyer = st.form_submit_button("Prédire")

# ---------- Appel de l'API ----------
if envoyer:
    try:
        with st.spinner("Prédiction en cours..."):
            reponse = requests.post(f"{API_URL}/predict", json=valeurs, timeout=10)
    except requests.exceptions.ConnectionError:
        st.error("Impossible de joindre l'API. Est-elle démarrée ?")
    except requests.exceptions.Timeout:
        st.error("L'API met trop de temps à répondre.")
    else:
        if reponse.status_code == 200:
            donnees = reponse.json()
            prediction = donnees.get("prediction")
            texte = LABELS.get(prediction, f"Résultat : {prediction}")
            if prediction == 1:
                st.success(f"✅ {texte}")
            else:
                st.error(f"⚠️ {texte}")
            st.metric("Prédiction brute", str(prediction))
            with st.expander("Réponse complète de l'API"):
                st.json(donnees)
        elif reponse.status_code == 422:
            st.error("Données refusées par l'API (422) : vérifiez les champs.")
            st.json(reponse.json())
        elif reponse.status_code == 500:
            st.error("Erreur interne de l'API (500).")
        else:
            st.error(f"Erreur inattendue : code {reponse.status_code}")
