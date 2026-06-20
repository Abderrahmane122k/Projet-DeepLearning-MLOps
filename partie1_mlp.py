import torch
import torch.nn as nn
import torch.nn.init as init
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# 1. Architecture
class MLP_Custom(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(30, 64)
        self.output = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        init.xavier_uniform_(self.hidden.weight)
        init.xavier_uniform_(self.output.weight)

    def forward(self, x):
        return self.output(self.relu(self.hidden(x)))

if __name__ == "__main__":
    print("=== ENTRAÎNEMENT PARTIE I (MLP) ===")
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP_Custom().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(50):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train_t.to(device)), y_train_t.to(device))
        loss.backward()
        optimizer.step()

    # SAUVEGARDE DU MODÈLE POUR LE SITE WEB
    torch.save(model.state_dict(), "mlp_breast_cancer.pth")
    print("Modèle MLP sauvegardé : mlp_breast_cancer.pth")