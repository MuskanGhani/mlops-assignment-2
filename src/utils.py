import torch
import os

def save_model(model, path="models/model.pth"):
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), path)
