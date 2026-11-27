"""Atelier 3 - ML pipeline orchestrated with Prefect.

Usage:
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (alias: entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
"""

import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "classifier.joblib"

REQUIREMENTS = next(
    (
        path
        for path in (
            BASE_DIR / "requirements.txt",
            BASE_DIR.parent / "requirements.txt",
        )
        if path.exists()
    ),
    BASE_DIR.parent / "requirements.txt",
)

PROJECT_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# --------------------------------------------------------------------------
# HELPER
# --------------------------------------------------------------------------
def run_cmd(cmd):
    """Run a command from the project folder and raise on failure."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        cwd=BASE_DIR,
    )

    if result.stdout:
        logger.info(result.stdout)

    if result.stderr:
        logger.warning(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(cmd)}\n"
            f"{result.stderr[-1500:]}"
        )

    return result.stdout


# --------------------------------------------------------------------------
# TASKS - setup and code quality
# --------------------------------------------------------------------------
@task(name="Install dependencies")
def install_dependencies():
    run_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(REQUIREMENTS),
        ]
    )


@task(name="Format code")
def format_code():
    run_cmd(
        [
            sys.executable,
            "-m",
            "black",
            *PROJECT_FILES,
        ]
    )


@task(name="Check code quality")
def code_quality():
    run_cmd(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            *PROJECT_FILES,
        ]
    )


@task(name="Check code security")
def code_security():
    run_cmd(
        [
            sys.executable,
            "-m",
            "bandit",
            "-q",
            "-ll",
            *PROJECT_FILES,
        ]
    )


@task(name="Run unit tests")
def unit_tests():
    run_cmd(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "tests",
        ]
    )


# --------------------------------------------------------------------------
# TASKS - data and model
# model_pipeline.py API:
#   prepare_data(data_filename)
#   train_model(X_train, y_train)
#   save_model(model, filename)
#   load_model(filename)
#   evaluate_model(model, X_test, y_test)
# --------------------------------------------------------------------------
@task(name="Prepare data")
def prepare_data_task():
    from model_pipeline import prepare_data

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    return prepare_data(str(DATA_PATH))


@task(name="Train model")
def train_model_task(X_train, y_train):
    from model_pipeline import train_model

    return train_model(X_train, y_train)


@task(name="Save model")
def save_model_task(model, path=str(MODEL_PATH)):
    from model_pipeline import save_model

    save_model(model, path)
    return path


@task(name="Load model")
def load_model_task(path=str(MODEL_PATH)):
    from model_pipeline import load_model

    if not Path(path).exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    return load_model(path)


@task(name="Evaluate model")
def evaluate_model_task(model, X_test, y_test):
    from model_pipeline import evaluate_model

    return evaluate_model(model, X_test, y_test)


@task(name="Predict customer churn")
def predict_task(model, X_test):
    prediction = model.predict(X_test[:1])
    print(f"Customer prediction: {prediction[0]}")
    return prediction


# --------------------------------------------------------------------------
# FLOWS
# --------------------------------------------------------------------------
@flow(name="install", log_prints=True)
def install_flow():
    install_dependencies()


@flow(name="code", log_prints=True)
def code_flow():
    """Format -> quality -> security -> unit tests."""
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train", log_prints=True)
def train_flow():
    """Prepare data -> train model -> save model."""
    X_train, _, y_train, _ = prepare_data_task()

    model = train_model_task(X_train, y_train)
    model_path = save_model_task(model)

    print(f"Model saved to: {model_path}")
    return model_path


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Prepare test data -> load model -> evaluate -> predict."""
    _, X_test, _, y_test = prepare_data_task()

    model = load_model_task()
    evaluate_model_task(model, X_test, y_test)
    predict_task(model, X_test)


@flow(name="all", log_prints=True)
def all_flow():
    """Install -> code checks -> train -> save -> evaluate -> predict."""
    install_dependencies()

    code_flow()

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(X_train, y_train)
    model_path = save_model_task(model)

    evaluate_model_task(model, X_test, y_test)
    predict_task(model, X_test)

    print(f"Complete pipeline finished. Model: {model_path}")
    return model_path


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a Prefect ML flow")
    parser.add_argument(
        "--flow",
        choices=FLOWS.keys(),
        default="all",
    )

    args = parser.parse_args()
    FLOWS[args.flow]()
