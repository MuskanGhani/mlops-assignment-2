from fastapi import FastAPI
import torch
from src.model import SimpleCNN

app = FastAPI()

model = SimpleCNN()
model.load_state_dict(torch.load("models/model.pth", map_location="cpu"))
model.eval()

@app.get("/")
def home():
    return {"msg": "ML Model API is running!"}
