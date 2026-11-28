import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

print("All libraries imported successfully!")

df = pd.read_csv("data/titanic.csv")

print(df.head())

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()
print("\nStatistical Summary:")
print(df.describe())
print("Missing Values:")
print(df.isnull().sum())
missing_percentage = (df.isnull().sum() / len(df)) * 100
print("\nMissing Value Percentage:")
print(missing_percentage)
sns.countplot(data=df, x="Survived")
plt.title("Passenger Survival Distribution")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.show()
plt.figure(figsize=(8, 5))

sns.histplot(df["Age"], kde=True)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()
sns.countplot(data=df, x="Sex", hue="Survived")

plt.title("Survival Based on Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.show()
plt.figure(figsize=(10, 6))

sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()
df["CabinKnown"] = df["Cabin"].notnull().astype(int)
df.drop(
    columns=["Cabin", "PassengerId", "Name", "Ticket"],
    inplace=True
)

print("Missing values after feature preparation:")
print(df.isnull().sum())
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
print(df.head())
X = df.drop("Survived", axis=1)
y = df["Survived"]
print("Input Features:")
print(X.head())
print("\nTarget Variable:")
print(y.head())
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("Preprocessing Completed Successfully!")
print("Training Shape:", X_train_processed.shape)
print("Testing Shape:", X_test_processed.shape)
feature_names = preprocessor.get_feature_names_out()
X_train_final = pd.DataFrame(
    X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_final = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test.index
)

print("Final Processed Training Dataset:")
print(X_train_final.head())

print("\nFinal Processed Testing Dataset:")
print(X_test_final.head())

X_train_final.to_csv("X_train_processed.csv", index=False)

X_test_final.to_csv("X_test_processed.csv", index=False)

y_train.to_csv("y_train.csv", index=False)

y_test.to_csv("y_test.csv", index=False)

print("All processed datasets saved successfully!")