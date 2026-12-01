from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / 'models/model.pkl')
student = pd.DataFrame({'study_hours': [7], 'attendance': [85]})
prediction = model.predict(student)[0]
print('Prediction:', 'Pass' if prediction == 1 else 'Fail')
