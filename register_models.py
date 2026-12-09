import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()
NAME = "churn-rf"

exp = client.get_experiment_by_name(NAME)
if exp is None:
    raise SystemExit(f"Experiment {NAME} introuvable : lancez d'abord le pipeline.")

runs = client.search_runs(
    [exp.experiment_id],
    filter_string="status = 'FINISHED' and metrics.roc_auc > 0",
    order_by=["metrics.roc_auc DESC", "metrics.accuracy DESC"],
)
for r in runs:
    print(r.info.run_id, r.info.run_name, r.data.metrics.get("roc_auc"))
if len(runs) < 2:
    raise SystemExit("Il faut au moins 2 runs FINISHED avec métriques.")

best, second = runs[0], runs[1]
v1 = mlflow.register_model(f"runs:/{best.info.run_id}/model", NAME)
v2 = mlflow.register_model(f"runs:/{second.info.run_id}/model", NAME)

client.set_registered_model_alias(NAME, "champion", v1.version)
client.set_registered_model_alias(NAME, "challenger", v2.version)
print("champion = v", v1.version, "| challenger = v", v2.version)
