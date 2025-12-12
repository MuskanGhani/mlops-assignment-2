import torch
import torch.nn as nn
import torch.optim as optim
from src.model import SimpleCNN
from src.data_loader import get_data
from src.utils import save_model

def train_model(epochs=1, lr=0.001):
    train_loader, test_loader = get_data()

    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    save_model(model)
    print("Model saved to models/model.pth")

if __name__ == "__main__":
    train_model()
