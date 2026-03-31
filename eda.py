# src/eda.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load training data
df = pd.read_csv("data/train.csv")

print("Dataset Shape:", df.shape)
print("\nColumns:\n", df.columns)
print("\nAttrition Distribution:\n", df["Attrition"].value_counts())

# Drop ID column 
df.drop("Employee ID", axis=1, inplace=True)

# Target distribution
sns.countplot(x="Attrition", data=df)
plt.title("Attrition Distribution")
plt.show()

# Numerical feature example
sns.boxplot(x="Attrition", y="Monthly Income", data=df)
plt.title("Monthly Income vs Attrition")
plt.show()

# Categorical feature example
sns.countplot(x="Overtime", hue="Attrition", data=df)
plt.title("Overtime vs Attrition")
plt.show()

# Correlation heatmap (numerical features only)
plt.figure(figsize=(10, 6))
sns.heatmap(df.select_dtypes(include="number").corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()