import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv(r'C:\Users\PC\cleaned_kidney_disease.csv')

X = df.drop('classification', axis=1)
y = df['classification']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_model = RandomForestClassifier(random_state=42)
lr_model = LogisticRegression(max_iter=1000, random_state=42)

rf_cv_scores = cross_val_score(rf_model, X, y, cv=5)
lr_cv_scores = cross_val_score(lr_model, X, y, cv=5)

print("--- 5-FOLD CROSS-VALIDATION COMPARISON ---")
print(f"Random Forest Mean Accuracy: {rf_cv_scores.mean() * 100:.2f}% (+/- {rf_cv_scores.std() * 100:.2f}%)")
print(f"Logistic Regression Mean Accuracy: {lr_cv_scores.mean() * 100:.2f}% (+/- {lr_cv_scores.std() * 100:.2f}%)\n")

rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)

print("--- RANDOM FOREST TEST EVALUATION ---")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

importances = rf_model.feature_importances_
feature_importance_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

print("\n--- TOP 10 FEATURE IMPORTANCE ---")
print(feature_importance_df.head(10))

joblib.dump(rf_model, r'C:\Users\PC\kidney_disease_model.pkl')
print("\nModel saved successfully to C:\\Users\\PC\\kidney_disease_model.pkl")