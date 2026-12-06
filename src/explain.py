import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# Load and prepare data (same pipeline)
df = pd.read_csv('data/german_credit_data.csv', index_col=0)
df.fillna('unknown', inplace=True)

le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col].astype(str))

df['Risk']=((df['Credit amount']>df['Credit amount'].median())&
            (df['Duration']>df['Duration'].median())).astype(int)

X=df.drop(['Risk','Credit amount','Duration','Sex'],axis=1)
y=df['Risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#train the best model
model=RandomForestClassifier(n_estimators=50,max_depth=None,min_samples_split=5,random_state=42)
model.fit(X_train,y_train)

# SHAP explanation
explainer=shap.TreeExplainer(model)
shap_values=explainer.shap_values(X_test)

# Plot 1 — Feature importance summary
plt.figure()
shap.summary_plot(shap_values[:, :, 1], X_test, show=False)
plt.tight_layout()
plt.savefig('models/shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: models/shap_summary.png")

# Plot 2 — Single prediction explanation
plt.figure()
shap.plots.waterfall(shap.Explanation(
    values=shap_values[0, :, 1],
    base_values=explainer.expected_value[1],
    data=X_test.iloc[0],
    feature_names=X_test.columns.tolist()
), show=False)
plt.tight_layout()
plt.savefig('models/shap_waterfall.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: models/shap_waterfall.png")

print("\nTop features by importance:")
feature_importance = pd.DataFrame({
    'feature': X_test.columns,
    'importance': np.abs(shap_values[:, :, 1]).mean(axis=0)
}).sort_values('importance', ascending=False)
print(feature_importance)

