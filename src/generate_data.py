# Generate synthetic student data for binary classification.
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(42)

study_hours = rng.integers(1, 11, 200)
attendance = rng.integers(40, 101, 200)
score = 5 * study_hours + 0.5 * attendance + rng.normal(0, 8, 200)

df = pd.DataFrame({
    'study_hours': study_hours,
    'attendance': attendance,
    'passed': (score >= 65).astype(int)
})
(ROOT / 'data').mkdir(exist_ok=True)
df.to_csv(ROOT / 'data/students.csv', index=False)
print(f'Created {len(df)} synthetic student records.')
