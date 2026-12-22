"""
Record what a training run used and what it scored.

Every run writes runs/<name>/<time>/run.json. When MLflow is installed the same
numbers are logged there too, so runs can be compared side by side:

    python -m pip install mlflow
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import json
import time

from rdr2_advisor.paths import REPO_DIR


RUN_DIR = REPO_DIR / "runs"
MLFLOW_URI = f"sqlite:///{(REPO_DIR / 'mlflow.db').as_posix()}"


def start_mlflow(name, params):
    """Open an MLflow run, or return None when full MLflow is not installed."""
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(name)
        mlflow.start_run()
        mlflow.log_params(params)
    except Exception as error:  # tracking must never stop a training run
        print(f"MLflow logging is off ({type(error).__name__}); using runs/ only")
        return None

    return mlflow


class Run:
    """Use as a context manager: with Run("card_reader", params) as run: ..."""

    def __init__(self, name, params, folder=RUN_DIR, use_mlflow=True):
        self.folder = folder / name / time.strftime("%Y%m%d-%H%M%S")
        self.record = {"name": name, "params": params, "history": [], "summary": {}}
        self.mlflow = start_mlflow(name, params) if use_mlflow else None

    def log(self, step, **metrics):
        self.record["history"].append({"step": step, **metrics})

        if self.mlflow:
            self.mlflow.log_metrics(metrics, step=step)

    def summarize(self, **metrics):
        self.record["summary"].update(metrics)

        if self.mlflow:
            self.mlflow.log_metrics(metrics)

    def __enter__(self):
        return self

    def __exit__(self, *problem):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / "run.json"
        path.write_text(json.dumps(self.record, indent=2) + "\n", encoding="utf-8")

        if self.mlflow:
            self.mlflow.end_run()

        return False
