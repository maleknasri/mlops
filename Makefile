
.PHONY: mlflow mlflow-stop

mlflow:
	nohup mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 > mlflow.log 2>&1 &
	@until curl -s http://127.0.0.1:5000/health > /dev/null; do sleep 2; done; echo "MLflow demarre"

mlflow-stop:
	pkill -f "[m]lflow server" || true
