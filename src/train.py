import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('data/german_credit_data.csv', index_col=0)

#basic cleaning
df.fillna('Unknown', inplace=True)

#encode categorical variables
le=LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col]=le.fit_transform(df[col].astype(str))

# Split data into features and target
# Engineer target variable — high risk if high credit amount + long duration
df['Risk'] = ((df['Credit amount'] > df['Credit amount'].median()) & 
              (df['Duration'] > df['Duration'].median())).astype(int)

X = df.drop(['Risk', 'Credit amount', 'Duration','Sex'], axis=1)
y = df['Risk']

# Split data into training and testing sets
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#MLflow experiment setup
mlflow.set_experiment("credit-risk0scoring")

#model1-Logistic Regression
with mlflow.start_run(run_name="logistic_regression"):
    model=LogisticRegression()
    model.fit(X_train,y_train)
    preds=model.predict(X_test)

    mlflow.log_param("model_type", "logistic_regression")
    mlflow.log_param("max_iter", 1000)
    mlflow.log_metric("accuracy", accuracy_score(y_test, preds))
    mlflow.log_metric("f1_score", f1_score(y_test, preds, average='weighted'))
    mlflow.log_metric("precision", precision_score(y_test, preds, average='weighted'))
    mlflow.log_metric("recall", recall_score(y_test, preds, average='weighted'))
    mlflow.sklearn.log_model(model, "model", skops_trusted_types=["sklearn.tree._tree.Tree"])
    print(f"Logistic Regression Accuracy: {accuracy_score(y_test, preds):.4f}")

# Model 2 — Random Forest
with mlflow.start_run(run_name="random_forest"):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    mlflow.log_param("model_type", "random_forest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", accuracy_score(y_test, preds))
    mlflow.log_metric("f1_score", f1_score(y_test, preds, average='weighted'))
    mlflow.log_metric("precision", precision_score(y_test, preds, average='weighted'))
    mlflow.log_metric("recall", recall_score(y_test, preds, average='weighted'))
    mlflow.sklearn.log_model(model, "model", skops_trusted_types=["sklearn.tree._tree.Tree"])
    print(f"Random Forest Accuracy: {accuracy_score(y_test, preds):.4f}")

print("Done. Run: mlflow ui")

from xgboost import XGBClassifier
import mlflow.xgboost


# Model 3 — XGBoost
with mlflow.start_run(run_name="xgboost"):
    model=XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train,y_train)
    preds=model.predict(X_test)

    mlflow.log_param("model type","xgboost")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("learning rate",0.1)
    mlflow.log_metric("accuracy",accuracy_score(y_test,preds))
    mlflow.log_metric("f1_score",f1_score(y_test,preds,average='weighted'))
    mlflow.log_metric("precision",precision_score(y_test,preds,average='weighted')) 
    mlflow.log_metric("recall",recall_score(y_test,preds,average='weighted'))
    mlflow.xgboost.log_model(model, "model")
    print(f"XGBoost Accuracy: {accuracy_score(y_test, preds):.4f}")


