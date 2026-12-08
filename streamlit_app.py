import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Prédiction de panne", page_icon="🔧")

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
st.title("🔧 Prédiction de panne")
st.write("Renseignez les caractéristiques de la machine puis lancez la prédiction.")

# ---------- Formulaire ----------
# ⚠️ Remplacer par les features de TON modèle (mêmes clés que /docs)
with st.form("formulaire_prediction"):
    temperature = st.number_input(
        "Température (°C)", min_value=0.0, max_value=150.0, value=70.0
    )
    vibration = st.slider("Vibration", min_value=0.0, max_value=10.0, value=2.5)
    type_machine = st.selectbox("Type de machine", ["A", "B", "C"])
    envoyer = st.form_submit_button("Prédire")

# ---------- Appel de l'API ----------
if envoyer:
    payload = {
        "temperature": temperature,
        "vibration": vibration,
        "type_machine": type_machine,
    }
    try:
        with st.spinner("Prédiction en cours..."):
            reponse = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    except requests.exceptions.ConnectionError:
        st.error("Impossible de joindre l'API. Est-elle démarrée ?")
    except requests.exceptions.Timeout:
        st.error("L'API met trop de temps à répondre.")
    else:
        if reponse.status_code == 200:
            prediction = reponse.json().get("prediction")
            if prediction == 1:
                st.error("⚠️ Panne probable")
            else:
                st.success("✅ Fonctionnement normal")
            st.metric("Prédiction brute", prediction)
        elif reponse.status_code == 422:
            st.error("Données refusées par l'API (422) : vérifiez les champs.")
        elif reponse.status_code == 500:
            st.error("Erreur interne de l'API (500).")
        else:
            st.error(f"Erreur inattendue : code {reponse.status_code}")
