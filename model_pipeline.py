import os
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")


def prepare_data():
    """Charge et prépare les données."""
    dataset = load_breast_cancer(as_frame=True)

    X = dataset.data
    y = dataset.target

    if X.empty or y.empty:
        raise ValueError("Le dataset est vide.")

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train_model(X_train, y_train):
    """Entraîne le modèle de classification."""
    if X_train.empty or len(y_train) == 0:
        raise ValueError("Les données d'entraînement sont vides.")

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)
    return model


def save_model(model):
    """Sauvegarde le modèle."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return MODEL_PATH


def load_model():
    """Charge le modèle sauvegardé."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Modèle introuvable.")

    return joblib.load(MODEL_PATH)


def evaluate_model(model, X_test, y_test):
    """Évalue les performances du modèle."""
    if X_test.empty or len(y_test) == 0:
        raise ValueError("Les données de test sont vides.")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return {
        "accuracy": accuracy,
        "report": classification_report(y_test, predictions, output_dict=True),
    }


def predict(model, data):
    """Effectue une prédiction."""
    if data is None or len(data) == 0:
        raise ValueError("Aucune donnée à prédire.")

    return model.predict(data)
