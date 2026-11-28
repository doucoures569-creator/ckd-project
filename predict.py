import pandas as pd
import joblib

model = joblib.load(r'C:\Users\PC\kidney_disease_model.pkl')

df = pd.read_csv(r'C:\Users\PC\cleaned_kidney_disease.csv')
feature_columns = df.drop('classification', axis=1).columns

patient_ckd = pd.DataFrame([[0.0] * len(feature_columns)], columns=feature_columns)
patient_ckd['pcv'] = -1.8
patient_ckd['hemo'] = -1.7
patient_ckd['sc'] = 2.1
patient_ckd['sg'] = -1.5
patient_ckd['al'] = 2.0
patient_ckd['htn'] = 1
patient_ckd['dm'] = 1

patient_healthy = pd.DataFrame([[0.0] * len(feature_columns)], columns=feature_columns)
patient_healthy['pcv'] = 0.8
patient_healthy['hemo'] = 0.9
patient_healthy['sc'] = -0.4
patient_healthy['sg'] = 0.9
patient_healthy['al'] = -0.7
patient_healthy['htn'] = 0
patient_healthy['dm'] = 0

for label, patient in [("Patient 1 (High Risk Profile)", patient_ckd), ("Patient 2 (Normal Profile)", patient_healthy)]:
    prediction = model.predict(patient)[0]
    probability = model.predict_proba(patient)[0]
    result = "Chronic Kidney Disease (CKD)" if prediction == 1 else "Healthy (Not CKD)"
    confidence = max(probability) * 100
    print(f"{label} -> Prediction: {result} (Confidence: {confidence:.2f}%)")