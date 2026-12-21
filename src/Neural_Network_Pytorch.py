import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

class NeuralNetworkPytorch(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        self.train_loss_path = []
        self.test_loss_path = []

    def forward(self, x):
        return self.layers(x)


def training(model, loader, loss_fn, optimizer):
    size = len(loader.dataset)
    model.train()
    running_loss = 0.0
    for batch_idx, (X, y) in enumerate(loader):
        X, y = X.to(device), y.to(device)

        pred = model(X)
        loss = loss_fn(pred, y)
        running_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch_idx % 100 == 0:
            current = (batch_idx + 1) * len(X)
            print(f"loss: {loss.item():>7f}  [{current:>5d}/{size:>5d}]")

    model.train_loss_path.append(running_loss / len(loader))

def eval_test(model, loader, loss_fn):
    size = len(loader.dataset)
    model.eval()
    test_loss, correct = 0.0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).sum().item()
    test_loss /= len(loader)
    model.test_loss_path.append(test_loss)
    accuracy = correct / size
    print(f"Test Error:\n Accuracy: {100*accuracy:>0.1f}%, Avg loss: {test_loss:>8f}\n")

def predict(model, loader):
    model.eval()
    predictions = []
    with torch.no_grad():
        for X, _ in loader:
            X = X.to(device)
            pred = model(X)
            predictions.extend(pred.argmax(1).cpu().numpy())
    return predictions