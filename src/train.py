import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib
import os

DATA_PATH = "data/dataset.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")

def train():
    df = pd.read_csv(DATA_PATH)
    X = df[["feature1", "feature2"]]
    y = df["label"]

    model = LogisticRegression()
    model.fit(X, y)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Model saved at", MODEL_PATH)

if __name__ == "__main__":
    train()
