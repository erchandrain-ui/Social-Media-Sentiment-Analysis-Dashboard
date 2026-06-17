import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from preprocessing import clean_text

# Sample dataset
data = {
    "text": [
        "I love this product",
        "This is amazing",
        "Very bad experience",
        "I hate it",
        "Great service",
        "Worst app ever",
        "I am happy",
        "Not good"
    ],
    "sentiment": [
        "positive",
        "positive",
        "negative",
        "negative",
        "positive",
        "negative",
        "positive",
        "negative"
    ]
}

df = pd.DataFrame(data)

# Clean text
df["text"] = df["text"].apply(clean_text)

# Features & labels
X = df["text"]
y = df["sentiment"]

# Vectorization
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vec, y)

# Create folder
os.makedirs("models", exist_ok=True)

# Save model & vectorizer
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("Model trained and saved successfully!")