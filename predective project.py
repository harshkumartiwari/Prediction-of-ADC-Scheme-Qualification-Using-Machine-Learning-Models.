# -*- coding: utf-8 -*-
"""
Final ADC Scheme Prediction Project
Author: HP
"""

# ===============================
# 1. IMPORT LIBRARIES
# ===============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 2. LOAD DATASET

df = pd.read_excel(r"C:\Users\HP\Downloads\ANNUAL SALE & ADC SCHEME 24-25 AS ON 24.02.2025.xlsx")

# 3. FIX COLUMN HEADERS
# Actual headers are in row index 1

df.columns = df.iloc[1]
df = df.drop([0, 1]).reset_index(drop=True)

# Clean column names
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.replace(" ", "_")
)

# 4. DROP EMPTY COLUMNS

df = df.dropna(axis=1, how='all')

# 5. CONVERT DATA TYPES SAFELY

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='ignore')

# 6. HANDLE MISSING VALUES
# Numeric → mean

num_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

# Categorical → mode
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Remove duplicates
df = df.drop_duplicates()

# 7. ENCODE TARGET VARIABLE

le = LabelEncoder()
df['ADC_QUALIFIED_OR_NOT'] = le.fit_transform(df['ADC_QUALIFIED_OR_NOT'])

# 8. EXPLORATORY DATA ANALYSIS

# Histogram (numeric only)
df[num_cols].hist(figsize=(12,12))
plt.suptitle("Numeric Feature Distribution")
plt.show()

# Count plot
sns.countplot(x='ADC_QUALIFIED_OR_NOT', data=df)
plt.title("ADC Qualification Status")
plt.show()

# Correlation heatmap (numeric only)
plt.figure(figsize=(10,8))
sns.heatmap(df[num_cols].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap (Numeric Features)")
plt.show()

# Boxplot
if 'TOTAL_AMOUNT' in df.columns:
    sns.boxplot(x='ADC_QUALIFIED_OR_NOT', y='TOTAL_AMOUNT', data=df)
    plt.title("Total Amount vs ADC Qualification")
    plt.show()

# 9. FEATURE & TARGET SELECTION

X = df.drop('ADC_QUALIFIED_OR_NOT', axis=1)
X = X.select_dtypes(include=['int64', 'float64'])   # IMPORTANT
Y = df['ADC_QUALIFIED_OR_NOT']

# 10. TRAIN TEST SPLIT

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# 11. FEATURE SCALING

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 12. MODEL TRAINING

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Naive Bayes": GaussianNB()
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train, Y_train)
    pred = model.predict(X_test)
    predictions[name] = pred
    results[name] = accuracy_score(Y_test, pred)

# 13. MODEL COMPARISON

for model, acc in results.items():
    print(model, "Accuracy:", round(acc * 100, 2), "%")

plt.bar(results.keys(), results.values())
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1)
plt.show()

# 14. BEST MODEL

best_model = max(results, key=results.get)
print("Best Model:", best_model)

best_pred = predictions[best_model]

# 15. CONFUSION MATRIX

cm = confusion_matrix(Y_test, best_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix - {best_model}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 16. CLASSIFICATION REPORT

print(classification_report(Y_test, best_pred))

# 17. FEATURE IMPORTANCE (LOGISTIC REGRESSION)

if best_model == "Logistic Regression":
    coef = models["Logistic Regression"].coef_[0]
    feature_importance = pd.Series(coef, index=X.columns)
    feature_importance.sort_values().plot(kind='barh')
    plt.title("Feature Importance - Logistic Regression")
    plt.show()
