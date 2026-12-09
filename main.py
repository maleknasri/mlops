import os
import shutil
import subprocess  # nosec B404
import sys

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
    predict,
    train_model_mlflow,
    evaluate_model_mlflow,
)


def install_dependencies():
    """Installe les dépendances du projet."""
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


def run_prepare():
    """Étape : préparation des données."""
    return prepare_data()


def run_train(X_train, y_train):
    """Étape : entraînement du modèle."""
    return train_model(X_train, y_train)


def run_save(model):
    """Étape : sauvegarde du modèle."""
    return save_model(model)


def run_load():
    """Étape : chargement du modèle."""
    return load_model()


def run_evaluate(model, X_test, y_test):
    """Étape : évaluation du modèle."""
    return evaluate_model(model, X_test, y_test)


def run_train_mlflow(X_train, y_train, n_estimators=100, max_depth=None):
    """Étape : entraînement suivi par MLflow (renvoie model, run_id)."""
    return train_model_mlflow(
        X_train, y_train, n_estimators=n_estimators, max_depth=max_depth
    )


def run_evaluate_mlflow(model, X_test, y_test, run_id):
    """Étape : évaluation loguée dans le run MLflow."""
    return evaluate_model_mlflow(model, X_test, y_test, run_id)


def run_predict(model, data):
    """Étape : prédiction."""
    return predict(model, data)


CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_format():
    """Formatage du code avec black."""
    subprocess.run(
        [sys.executable, "-m", "black", *CODE_FILES], check=True
    )  # nosec B603


def run_quality():
    """Qualité du code avec flake8."""
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "flake8", "--max-line-length=88", *CODE_FILES],
        check=True,
    )


def run_security():
    """Sécurité du code avec bandit."""
    subprocess.run(
        [sys.executable, "-m", "bandit", "-q", *CODE_FILES], check=True
    )  # nosec B603


def run_tests():
    """Exécution des tests unitaires avec pytest."""
    subprocess.run(  # nosec B603
        [sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"],
        check=True,
    )


REPO_URL = "https://github.com/maleknasri/mlops.git"


def run_git_sync():
    """Récupère le projet : git pull si le dépôt existe, sinon git clone."""
    if os.path.isdir(".git"):
        cmd = ["git", "pull", "--ff-only", "origin", "main"]
    else:
        cmd = ["git", "clone", REPO_URL, "mlops"]
    subprocess.run(cmd, check=True)  # nosec B603 B607


def run_clean():
    """Supprime le modèle généré et les caches."""
    for path in ["models", ".pytest_cache", "__pycache__"]:
        shutil.rmtree(path, ignore_errors=True)


def run_pipeline():
    """Exécute toutes les étapes du pipeline ML."""
    print("1. Préparation des données...")
    X_train, X_test, y_train, y_test = run_prepare()

    print("2. Entraînement...")
    model = run_train(X_train, y_train)

    print("3. Sauvegarde...")
    run_save(model)

    print("4. Chargement...")
    loaded_model = run_load()

    print("5. Évaluation...")
    results = run_evaluate(loaded_model, X_test, y_test)
    print("Accuracy :", results["accuracy"])

    print("6. Prédiction...")
    print(run_predict(loaded_model, X_test.head(5)))

    return results


if __name__ == "__main__":
    run_pipeline()
