import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

# Load and prepare data (same as train.py)
df = pd.read_csv('data/german_credit_data.csv', index_col=0)
df.fillna('unknown', inplace=True)

le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col].astype(str))

df['Risk'] = ((df['Credit amount'] > df['Credit amount'].median()) &
              (df['Duration'] > df['Duration'].median())).astype(int)

X = df.drop(['Risk', 'Credit amount', 'Duration', 'Sex'], axis=1)
y = df['Risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlflow.set_experiment("credit-risk-tuning")

# Hyperparameter grid
n_estimators_options = [50, 100, 200]
max_depth_options = [3, 5, 10, None]
min_samples_split_options = [2, 5, 10]

best_accuracy = 0
best_params = {}

for n_est in n_estimators_options:
    for max_dep in max_depth_options:
        for min_split in min_samples_split_options:
            with mlflow.start_run(run_name=f"rf_n{n_est}_d{max_dep}_s{min_split}"):
                model = RandomForestClassifier(
                    n_estimators=n_est,
                    max_depth=max_dep,
                    min_samples_split=min_split,
                    random_state=42
                )
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

                acc = accuracy_score(y_test, preds)
                f1 = f1_score(y_test, preds, average='weighted')
                prec = precision_score(y_test, preds, average='weighted')
                rec = recall_score(y_test, preds, average='weighted')

                mlflow.log_param("n_estimators", n_est)
                mlflow.log_param("max_depth", max_dep)
                mlflow.log_param("min_samples_split", min_split)
                mlflow.log_metric("accuracy", acc)
                mlflow.log_metric("f1_score", f1)
                mlflow.log_metric("precision", prec)
                mlflow.log_metric("recall", rec)
                mlflow.sklearn.log_model(model, "model", skops_trusted_types=["sklearn.tree._tree.Tree"])

                if acc > best_accuracy:
                    best_accuracy = acc
                    best_params = {
                        "n_estimators": n_est,
                        "max_depth": max_dep,
                        "min_samples_split": min_split
                    }

                print(f"n_est={n_est}, max_depth={max_dep}, min_split={min_split} → Accuracy: {acc:.4f}")

print(f"\nBest Accuracy: {best_accuracy:.4f}")
print(f"Best Params: {best_params}")