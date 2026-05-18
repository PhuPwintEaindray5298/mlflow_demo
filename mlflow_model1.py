import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow

X,y = datasets.load_iris(return_X_y=True)

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)

params = {
    "solver":"lbfgs",
    "max_iter":1000,
    
    "random_state":8888
}





mlflow.set_experiment("sklearn model logging")

#with mlflow.start_run(run_name="model demo"):
#    mlflow.log_params(params)
#    lr = LogisticRegression(**params)
#    lr.fit(X_train,y_train)
#    mlflow.sklearn.log_model(sk_model=lr,name='logistic_regression_model')


#Enable autologging for scikit-learn
mlflow.sklearn.autolog()
with mlflow.start_run(run_name="model demo auto"):
    
    lr = LogisticRegression(**params)
    lr.fit(X_train,y_train)

    #runs:/<run_name>/model_name
    mlflow.sklearn.log_model(sk_model=lr,name='logistic_regression_model',registered_model_name='best-production-model')