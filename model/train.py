import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("../data/products.csv", keep_default_na=False)

print(df.isnull().sum())

df = df.fillna("None")

attributes = [
    "silhouette",
    "fabric",
    "neckline",
    "sleeve",
    "length",
    "embellishment",
    "color",
    "category"
]

models = {}

for attr in attributes:
    X = df["description"]
    y = df[attr]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")

    print(f"\nAttribute: {attr}")
    print("Accuracy:", round(accuracy, 2))
    print("F1 Score:", round(f1, 2))

    models[attr] = pipeline

joblib.dump(models, "model.pkl")

print("\nModel saved successfully.")