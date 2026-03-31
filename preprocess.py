# src/preprocess.py

import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess(df):
    """
    Drops ID column and splits features and target
    """
    # Drop non-informative column
    df = df.drop("Employee ID", axis=1)

    # Separate target and features
    y = df["Attrition"]
    X = df.drop("Attrition", axis=1)

    # One-hot encoding for categorical variables
    X = pd.get_dummies(X, drop_first=True)

    return X, y


def scale_data(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled