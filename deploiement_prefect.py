"""Step 05 - Schedule the flows once a day.

Terminal 1: prefect server start
Terminal 2: prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
            python deploiement_prefect.py          (the "worker")
Terminal 3: prefect deployment ls
            prefect deployment run 'all/ml-pipeline-all'
            prefect deployment run 'train/ml-pipeline-train'
"""

from prefect import serve

from pipeline_prefect import all_flow, code_flow, evaluate_flow, install_flow, train_flow

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",  # every day at 02:00
            tags=["full-pipeline", "mlops"],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            cron="0 3 * * *",  # every day at 03:00
            tags=["training", "mlops"],
        ),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code-quality", "mlops"]),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
    )
