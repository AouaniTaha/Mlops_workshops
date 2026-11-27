from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent

# Add the project folder to Python's import path
sys.path.insert(0, str(BASE_DIR))

import numpy as np

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
)

DATA_PATH = BASE_DIR / "Churn_Modelling.csv"


def test_prepare_data():
    """Test that the dataset is prepared correctly."""
    x_train, x_test, y_train, y_test = prepare_data(
        str(DATA_PATH)
    )

    assert len(x_train) > 0
    assert len(x_test) > 0
    assert len(y_train) == len(x_train)
    assert len(y_test) == len(x_test)

    assert "Exited" not in x_train.columns


def test_train_save_load_predict(tmp_path):
    """Test training, saving, loading and prediction."""
    x_train = np.array(
        [
            [25, 1],
            [35, 0],
            [45, 1],
            [55, 0],
            [30, 1],
            [40, 0],
        ]
    )

    y_train = np.array([0, 1, 0, 1, 0, 1])

    model = train_model(x_train, y_train)

    model_path = tmp_path / "test_model.joblib"

    save_model(model, str(model_path))

    loaded_model = load_model(str(model_path))

    predictions = loaded_model.predict(x_train)

    assert len(predictions) == len(x_train)
    assert model_path.exists()