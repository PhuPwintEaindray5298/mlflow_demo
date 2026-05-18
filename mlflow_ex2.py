import mlflow

mlflow.set_experiment("demo experiment")

with mlflow.start_run(run_name="test artifact"):
    mlflow.log_artifact("mlflow_ex1.py")