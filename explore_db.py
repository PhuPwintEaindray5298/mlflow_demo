import sqlite3
import pandas as pd

connection = sqlite3.connect("mlflow.db")

tables = pd.read_sql_query("select name from sqlite_master where type='table';",connection)

runs_df = pd.read_sql_query("select * from runs;",connection)

print(runs_df.head())
print(runs_df.columns)