# Data: Breast Cancer Wisconsin (Diagnostic), UCI ML Repository, CC BY 4.0
# https://doi.org/10.24432/C5DW2B
# Libraries: pandas, scikit-learn, joblib
import joblib
import sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

df = pd.read_csv("processed_breast_cancer.csv")
X = df.drop(columns="diagnosis")
y = df["diagnosis"]          # 0 = benign, 1 = malignant

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("X:", X.shape, " y:", y.shape)
print("Train:", X_train.shape, " Test:", X_test.shape)

# The scaler is fitted on training data only, inside the pipeline
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\nTraining accuracy:", round(accuracy_score(y_train, model.predict(X_train)), 4))
print("\nTEST SET RESULTS (positive class = malignant)")
print("Accuracy :", round(accuracy_score(y_test, pred), 4))
print("Precision:", round(precision_score(y_test, pred), 4))
print("Recall   :", round(recall_score(y_test, pred), 4))
print("F1-score :", round(f1_score(y_test, pred), 4))
print("\nConfusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=["benign", "malignant"], digits=4))

joblib.dump(model, "breast_cancer_model.joblib")
loaded = joblib.load("breast_cancer_model.joblib")
print("Reloaded model gives same predictions:", bool((loaded.predict(X_test) == pred).all()))
print("Sample predictions:", loaded.predict(X_test.head()).tolist())
print("Actual values     :", y_test.head().tolist())
print("scikit-learn", sklearn.__version__, "| joblib", joblib.__version__)
