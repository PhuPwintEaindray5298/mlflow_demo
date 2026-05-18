import mlflow
import pandas as pd

mlflow.set_experiment("Logging")

with mlflow.start_run(run_name="logging demo",run_id="5e24bc90cb8b4e8bb6f07af7a9df052e"):
    # Paramaeters logging 
        #key values and dictionary
    mlflow.log_param("learning_rate",0.03)
    mlflow.log_param("epoc",100)
    parameters = {
        "learning_rate1":0.04,
        "epochs_1":70
    }

    mlflow.log_params(params=parameters)

    #Metrics logging
    mlflow.log_metric("accuracy",'90')
    metrics = {
        "accuracy1":'93'
    }
    mlflow.log_metrics(metrics)

    #Artifacts logging
    artifact_path = 'log_graph_mlflow.png'
    mlflow.log_artifact(artifact_path)

    demo_df = pd.DataFrame({"name":["Daniel","Sam"]})
    mlflow.log_table(demo_df,'demo_df.json')

    movies_df = pd.read_csv('movies.csv')
    mlflow.log_table(movies_df,'movies.json')

    