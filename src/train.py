# Train and evaluate the Logistic Regression classification model.
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / 'data/students.csv')
X = df[['study_hours', 'attendance']]
y = df['passed']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = LogisticRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print(f'Accuracy: {accuracy_score(y_test, predictions):.2%}')
print(classification_report(y_test, predictions, target_names=['Fail', 'Pass']))
(ROOT / 'models').mkdir(exist_ok=True)
joblib.dump(model, ROOT / 'models/model.pkl')
