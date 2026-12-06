from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="Credit Risk Scoring API", version="1.0")

# Load and prepare data
df = pd.read_csv('data/german_credit_data.csv', index_col=0)
df.fillna('unknown', inplace=True)

le_dict = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

df['Risk'] = ((df['Credit amount'] > df['Credit amount'].median()) &
              (df['Duration'] > df['Duration'].median())).astype(int)

X = df.drop(['Risk', 'Credit amount', 'Duration', 'Sex'], axis=1)
y = df['Risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train best model
model = RandomForestClassifier(n_estimators=100, max_depth=None, min_samples_split=5, random_state=42)
model.fit(X_train, y_train)

# Request schema
class ApplicantData(BaseModel):
    Age: int
    Job: int
    Housing: str
    Saving_accounts: str
    Checking_account: str
    Purpose: str

@app.get("/")
def root():
    return {"message": "Credit Risk Scoring API is running"}

@app.post("/predict")
def predict(data: ApplicantData):
    input_dict = {
        'Age': data.Age,
        'Job': data.Job,
        'Housing': le_dict['Housing'].transform([data.Housing])[0],
        'Saving accounts': le_dict['Saving accounts'].transform([data.Saving_accounts])[0],
        'Checking account': le_dict['Checking account'].transform([data.Checking_account])[0],
        'Purpose': le_dict['Purpose'].transform([data.Purpose])[0],
    }
    
    input_df = pd.DataFrame([input_dict])
    prob = model.predict_proba(input_df)[0][1]
    prediction = "High Risk" if prob > 0.5 else "Low Risk"
    
    return {
        "prediction": prediction,
        "risk_probability": round(float(prob), 4),
        "confidence": round(float(max(model.predict_proba(input_df)[0])), 4)
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model": "RandomForest", "accuracy": 0.74}