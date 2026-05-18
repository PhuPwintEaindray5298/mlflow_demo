import mlflow

model_url = "models:/best-production-model/2"

mlflow_model_registry = mlflow.sklearn.load_model(model_url)

print(mlflow_model_registry)