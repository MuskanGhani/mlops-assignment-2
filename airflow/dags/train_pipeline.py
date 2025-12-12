from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="train_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule_interval="@daily",
    catchup=False
):

    train_task = BashOperator(
        task_id="train_model",
        bash_command="python src/train.py"
    )
