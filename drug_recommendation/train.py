# train.py - trains the Drug Recommendation model
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv("drug_dataset.csv")

X = df.drop(columns=["RecommendedDrug"])
y = df["RecommendedDrug"]

cat_cols = ["Sex", "BP", "Cholesterol"]
num_cols = ["Age", "Na_to_K"]
bin_cols = ["Headache", "Nausea", "Dizziness"]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols),
    ("bin", "passthrough", bin_cols)
])

pipe = Pipeline([("prep", preprocess), ("model", RandomForestClassifier(n_estimators=300, random_state=42))])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(pipe, "drug_recommender_model.pkl")
print("Saved model to drug_recommender_model.pkl")
