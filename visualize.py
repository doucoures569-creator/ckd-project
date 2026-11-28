import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay

df = pd.read_csv(r'C:\Users\PC\cleaned_kidney_disease.csv')
model = joblib.load(r'C:\Users\PC\kidney_disease_model.pkl')

X = df.drop('classification', axis=1)
y = df['classification']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_pred = model.predict(X_test)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=['Healthy (0)', 'CKD (1)'],
    cmap='Blues',
    ax=axes[0]
)
axes[0].set_title('Confusion Matrix (Test Set)')

importances = model.feature_importances_
feature_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
top_features = feature_df.sort_values(by='Importance', ascending=True).tail(10)

axes[1].barh(top_features['Feature'], top_features['Importance'], color='#2b5c8f')
axes[1].set_title('Top 10 Most Important Features')
axes[1].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig(r'C:\Users\PC\model_evaluation_charts.png', dpi=300)
print("Charts saved successfully to C:\\Users\\PC\\model_evaluation_charts.png")
plt.show()