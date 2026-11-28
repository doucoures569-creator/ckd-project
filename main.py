import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(r'C:\Users\PC\kidney_disease.csv')

if 'id' in df.columns:
    df = df.drop('id', axis=1)

df = df.replace(r'^\s*$', np.nan, regex=True)
df = df.replace(r'\t', '', regex=True)
df = df.replace(r'\?', np.nan, regex=True)

for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].astype(str).str.strip()

numeric_cols = ['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc']
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

binary_mappings = {
    'rbc': {'normal': 0, 'abnormal': 1},
    'pc': {'normal': 0, 'abnormal': 1},
    'pcc': {'notpresent': 0, 'present': 1},
    'ba': {'notpresent': 0, 'present': 1},
    'htn': {'no': 0, 'yes': 1},
    'dm': {'no': 0, 'yes': 1},
    'cad': {'no': 0, 'yes': 1},
    'pe': {'no': 0, 'yes': 1},
    'ane': {'no': 0, 'yes': 1},
    'appet': {'poor': 0, 'good': 1},
    'classification': {'notckd': 0, 'ckd': 1}
}

for col, mapping in binary_mappings.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)

for col in numeric_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

for col in df.columns:
    if df[col].dtype in [float, int] and col not in numeric_cols:
        df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 0)
    elif df[col].dtype == object:
        df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'unknown')

scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

df.to_csv(r'C:\Users\PC\cleaned_kidney_disease.csv', index=False)
print("Preprocessing completed successfully! File saved.")