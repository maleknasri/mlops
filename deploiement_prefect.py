from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

TZ = "Africa/Tunis"

if __name__ == "__main__":
    deployments = [
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=TZ),  # chaque nuit à 2h
            tags=["mlops", "full-pipeline"],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedule=Cron("0 3 * * 1", timezone=TZ),  # lundi à 3h
            tags=["mlops", "training"],
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedule=Cron("0 * * * *", timezone=TZ),  # toutes les heures
            tags=["mlops", "prediction"],
        ),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["mlops", "evaluation"],
        ),
        install_flow.to_deployment(
            name="ml-pipeline-install",
            tags=["mlops", "setup"],
        ),
        clean_flow.to_deployment(
            name="ml-pipeline-clean",
            tags=["mlops", "maintenance"],
        ),
        code_flow.to_deployment(
            name="ml-pipeline-code",
            tags=["mlops", "code-quality"],
        ),
    ]
    serve(*deployments)
