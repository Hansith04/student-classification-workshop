from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]


def test_classification():
    # Load the synthetic dataset
    df = pd.read_csv(ROOT / "data/students.csv")

    # Validate the dataset
    assert len(df) == 200
    assert set(df["passed"]) == {0, 1}

    # Load the trained model
    model = joblib.load(ROOT / "models/model.pkl")

    # Create a sample student
    student = pd.DataFrame({
        "study_hours": [7],
        "attendance": [85]
    })

    # Verify the prediction
    assert model.predict(student)[0] == 1