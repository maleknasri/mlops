from prefect import serve

from pipeline_prefect import all_flow, code_flow, evaluate_flow, train_flow

if __name__ == "__main__":
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",  # tous les jours à 02:00
        tags=["mlops", "full-pipeline"],
    )
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        tags=["mlops", "training"],
    )
    evaluate_deployment = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["mlops", "evaluation"],
    )
    code_deployment = code_flow.to_deployment(
        name="ml-pipeline-code",
        tags=["mlops", "code-quality"],
    )

    serve(
        all_deployment,
        train_deployment,
        evaluate_deployment,
        code_deployment,
    )
