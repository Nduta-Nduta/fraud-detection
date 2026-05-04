import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data.csv")

print("\n================ DATA PREVIEW ================")
print(df.head())

print("\n================ CLASS DISTRIBUTION ================")
print(df["is_fraud"].value_counts())

# =========================
# FEATURES / TARGET
# =========================
y = df["is_fraud"]
X = df.drop("is_fraud", axis=1)

X = pd.get_dummies(X, drop_first=True)

# =========================
# TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# 1. BASELINE MODEL (LOGISTIC REGRESSION)
# =====================================================
log_model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    solver="liblinear"
)

log_model.fit(X_train, y_train)
log_probs = log_model.predict_proba(X_test)[:, 1]

log_threshold = 0.3
log_pred = (log_probs > log_threshold).astype(int)

print("\n================ LOGISTIC REGRESSION ================")
print(confusion_matrix(y_test, log_pred))
print(classification_report(y_test, log_pred))

# =====================================================
# 2. STRONGER MODEL (RANDOM FOREST)
# =====================================================
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)
rf_probs = rf_model.predict_proba(X_test)[:, 1]

rf_threshold = 0.25
rf_pred = (rf_probs > rf_threshold).astype(int)

print("\n================ RANDOM FOREST MODEL ================")
print(confusion_matrix(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

# =====================================================
# 3. FEATURE IMPORTANCE (INTERVIEW GOLD)
# =====================================================
importance = rf_model.feature_importances_

feat_df = pd.DataFrame({
    "feature": X.columns,
    "importance": importance
}).sort_values(by="importance", ascending=False)

print("\n================ TOP FEATURES DRIVING FRAUD ================")
print(feat_df.head(10))

# =====================================================
# 4. BUSINESS INSIGHTS
# =====================================================
print("\n================ BUSINESS SUMMARY ================")

print("Total fraud cases:", sum(y_test))
print("RF detected fraud:", sum(rf_pred))
print("RF missed fraud:", sum((y_test == 1) & (rf_pred == 0)))

print("\nKey Insight:")
print("- Model prioritises fraud detection (recall > precision tradeoff)")
print("- Threshold tuning used to balance risk sensitivity")
print("- Key drivers include transaction behaviour and risk signals")