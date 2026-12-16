import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib


df = pd.read_csv("fraud.csv")
print(df.head())
print(df.shape)
print(df["isFraud"].value_counts())

#Day 2 
print("Empty values:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print(df.info())
print(df.describe())

print(df["type"].value_counts())
print(df[df["isFraud"] == 1]["type"].value_counts())

df[df["isFraud"] == 1]["type"].value_counts().plot(kind="bar")
plt.title("Fraud by transaction type")
plt.show()

#duplicates
df = df.drop_duplicates()

#columns that model does not not to require to tran
df = df.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"])

#text into number
df = pd.get_dummies(df, columns=["type"], drop_first=True)

print(df.shape)
print(df.head())

X = df.drop(columns=["isFraud"])
y = df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=50, class_weight="balanced", random_state=42, n_jobs=-1)

model.fit(X_train, y_train)

pred = model.predict(X_test)
print(classification_report(y_test, pred))

probs = model.predict_proba(X_test)[:, 1]
pred2 = (probs > 0.3).astype(int)
print(classification_report(y_test, pred2))

joblib.dump(model, "model.pkl")
joblib.dump(list(X.columns), "columns.pkl")