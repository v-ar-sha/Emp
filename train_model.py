# src/train_model.py

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

from preprocess import preprocess, scale_data

# Load data
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

# Preprocess
X_train, y_train = preprocess(train_df)
X_test, y_test = preprocess(test_df)

# Handle class imbalance (TRAIN ONLY)
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

# Scale data (needed for Logistic Regression & KNN)
X_train_scaled, X_test_scaled = scale_data(X_train, X_test)


#LOGISTIC REGRESSION

print("\n===== Logistic Regression =====")

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)

print(classification_report(y_test, y_pred_lr))
print(confusion_matrix(y_test, y_pred_lr))


#  K‑NEAREST NEIGHBORS (KNN)
print("\n===== KNN =====")

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

y_pred_knn = knn.predict(X_test_scaled)

print(classification_report(y_test, y_pred_knn))
print(confusion_matrix(y_test, y_pred_knn))

#  RANDOM FOREST

print("\n===== Random Forest =====")

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"   # important for attrition
)

rf.fit(X_train, y_train)   # no scaling needed

y_pred_rf = rf.predict(X_test)

print(classification_report(y_test, y_pred_rf))
print(confusion_matrix(y_test, y_pred_rf))