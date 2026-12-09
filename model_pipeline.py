import json
import os
import subprocess  # nosec B404

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")

DATA_PATH = os.getenv("DATA_PATH", "Churn_Modelling.csv")
TARGET = "Exited"
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", "Geography"]

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "churn-rf"
mlflow.set_tracking_uri(MLFLOW_URI)


def prepare_data():
    """Charge et prépare les données (même nettoyage que le notebook)."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset introuvable : {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    if df.empty:
        raise ValueError("Le dataset est vide.")

    df = df.drop(columns=DROP_COLUMNS)
    df["Gender"] = (df["Gender"] == "Male").astype(int)

    X = df.drop(columns=[TARGET]).astype("float64")
    y = df[TARGET]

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


# ---------------------------------------------------------------
# MLFLOW
# ---------------------------------------------------------------
def get_git_commit():
    """Hash court du commit courant (relie le run au code)."""
    try:
        out = subprocess.check_output(  # nosec B603 B607
            ["git", "rev-parse", "--short", "HEAD"], text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def train_model_mlflow(
    X_train, y_train, n_estimators=100, max_depth=None, random_state=42
):
    """Entraîne le modèle et logue params, tags et modèle dans MLflow.

    Renvoie (model, run_id) pour que l'évaluation rouvre le même run.
    """
    if X_train.empty or len(y_train) == 0:
        raise ValueError("Les données d'entraînement sont vides.")

    mlflow.set_experiment(EXPERIMENT_NAME)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )

    run_name = f"rf-{n_estimators}-arbres"
    if max_depth is not None:
        run_name += f"-prof{max_depth}"

    with mlflow.start_run(run_name=run_name) as run:
        model.fit(X_train, y_train)

        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "random_state": random_state,
                "test_size": 0.2,
                "n_train_samples": len(X_train),
                "n_features": X_train.shape[1],
            }
        )
        mlflow.set_tags(
            {
                "author": "malek",
                "model_name": "RandomForestClassifier",
                "dataset": "Churn_Modelling",
                "git_commit": get_git_commit(),
            }
        )
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        run_id = run.info.run_id

    return model, run_id


def evaluate_model_mlflow(model, X_test, y_test, run_id):
    """Évalue le modèle et logue métriques + artefacts dans le même run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    results = evaluate_model(model, X_test, y_test)
    weighted = results["report"]["weighted avg"]
    proba = model.predict_proba(X_test)[:, 1]

    os.makedirs("artifacts", exist_ok=True)
    cm_path = "artifacts/confusion_matrix.png"
    report_path = "artifacts/classification_report.json"

    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
    plt.savefig(cm_path)
    plt.close()

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results["report"], f, indent=2)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(
            {
                "accuracy": results["accuracy"],
                "precision": weighted["precision"],
                "recall": weighted["recall"],
                "f1": weighted["f1-score"],
                "roc_auc": roc_auc_score(y_test, proba),
            }
        )
        mlflow.log_artifact(cm_path)
        mlflow.log_artifact(report_path)

    return results
