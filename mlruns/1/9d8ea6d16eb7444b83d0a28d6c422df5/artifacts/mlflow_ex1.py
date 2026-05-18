import mlflow

mlflow.set_experiment('demo experiment')

with mlflow.start_run(run_name="first run"):
    mlflow.log_params({"theta1":"100"})

with mlflow.start_run(run_name="second run"):
    mlflow.log_params({"theta1":"200"})

with mlflow.start_run(run_name="third run"):
    mlflow.log_params({"theta1":"300"})