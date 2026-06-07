import pandas as pd
import numpy as np
import os

import matplotlib.pyplot as plt
import seaborn as sns

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
graphs_dir = os.path.join(script_dir, "graphs")
os.makedirs(graphs_dir, exist_ok=True)

df = pd.read_csv(csv_path)

print("First 5 rows of dataset:")
print(df.head())

print("\nMissing values per column:")
print(df.isnull().sum())

# Fix TotalCharges column - convert to numeric and handle empty strings
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print("\nMissing values after fixing TotalCharges:")
print(df.isnull().sum())

# Drop rows with missing TotalCharges
df = df.dropna()

df.drop("customerID", axis=1, inplace=True)

df = pd.get_dummies(df, drop_first=True)

X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

from sklearn.metrics import accuracy_score

acc_lr = accuracy_score(y_test, pred_lr)
print("\nLogistic Regression Accuracy:", acc_lr)

from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

print("\nModel Comparison:")
print("Logistic:", accuracy_score(y_test, pred_lr))
print("Decision Tree:", accuracy_score(y_test, pred_dt))
print("Random Forest:", accuracy_score(y_test, pred_rf))

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, pred_rf)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.savefig(os.path.join(graphs_dir, "confusion_matrix.png"))
plt.close()

from sklearn.metrics import roc_curve, auc

probs = rf.predict_proba(X_test)[:, 1]
fpr, tpr, threshold = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"AUC={roc_auc:.2f}")
plt.plot([0, 1], [0, 1])
plt.legend()
plt.title("ROC Curve")
plt.savefig(os.path.join(graphs_dir, "roc_curve.png"))
plt.close()

models = ["Logistic", "Decision Tree", "Random Forest"]
scores = [
    accuracy_score(y_test, pred_lr),
    accuracy_score(y_test, pred_dt),
    accuracy_score(y_test, pred_rf)
]
plt.figure(figsize=(8, 5))
plt.bar(models, scores)
plt.ylabel("Accuracy")
plt.title("Model Comparison")
plt.savefig(os.path.join(graphs_dir, "model_comparison.png"))
plt.close()
