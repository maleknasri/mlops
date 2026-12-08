import argparse

from prefect import flow, task

import main as steps


# ---------------------------------------------------------------
# TASKS
# ---------------------------------------------------------------
@task(name="Récupérer le projet (git)")
def git_task():
    steps.run_git_sync()


@task(name="Installer les dépendances")
def install_task():
    steps.install_dependencies()


@task(name="Formatage du code")
def format_task():
    steps.run_format()


@task(name="Qualité du code")
def quality_task():
    steps.run_quality()


@task(name="Sécurité du code")
def security_task():
    steps.run_security()


@task(name="Tests unitaires")
def tests_task():
    steps.run_tests()


@task(name="Préparation des données")
def prepare_task():
    return steps.run_prepare()


@task(name="Entraînement du modèle")
def train_task(X_train, y_train):
    return steps.run_train(X_train, y_train)


@task(name="Sauvegarder le modèle")
def save_task(model):
    return steps.run_save(model)


@task(name="Charger le modèle")
def load_task():
    return steps.run_load()


@task(name="Évaluer le modèle")
def evaluate_task(model, X_test, y_test):
    results = steps.run_evaluate(model, X_test, y_test)
    print(f"Accuracy : {results['accuracy']:.4f}")
    return results


@task(name="Prédiction")
def predict_task(model, data):
    preds = steps.run_predict(model, data)
    print(f"Prédictions : {preds}")
    return preds


@task(name="Nettoyage")
def clean_task():
    steps.run_clean()


# ---------------------------------------------------------------
# FLOWS
# ---------------------------------------------------------------
@flow(name="code")
def code_flow():
    """Git, installation, formatage, qualité, sécurité et tests unitaires."""
    git_task()
    install_task()
    format_task()
    quality_task()
    security_task()
    tests_task()


@flow(name="all")
def all_flow():
    """Code + préparation, entraînement, sauvegarde, évaluation."""
    code_flow()
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    return evaluate_task(model, X_test, y_test)


@flow(name="train")
def train_flow():
    """Préparation des données + entraînement (+ sauvegarde)."""
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    return model


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle + évaluation."""
    _, X_test, _, y_test = prepare_task()
    model = load_task()
    return evaluate_task(model, X_test, y_test)


@flow(name="install")
def install_flow():
    """Installation des dépendances."""
    install_task()


@flow(name="predict")
def predict_flow():
    """Chargement du modèle + prédiction sur 5 exemples."""
    _, X_test, _, _ = prepare_task()
    model = load_task()
    return predict_task(model, X_test.head(5))


@flow(name="clean")
def clean_flow():
    """Suppression du modèle et des caches."""
    clean_task()


# ---------------------------------------------------------------
# LANCEMENT
# ---------------------------------------------------------------
FLOWS = {
    "install": install_flow,
    "predict": predict_flow,
    "clean": clean_flow,
    "all": all_flow,
    "code": code_flow,
    "train": train_flow,
    "evaluate": evaluate_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML avec Prefect")
    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        default="all",
        help="Flow à exécuter",
    )
    args = parser.parse_args()
    FLOWS[args.flow]()
