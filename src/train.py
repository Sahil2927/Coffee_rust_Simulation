import torch
import torch.optim as optim
import torch.nn as nn
from fdm_solver import run_fdm
from nn_model import ODE_NeuralNetwork
from utils import prepare_data
import joblib
import os

# Parameters
a, beta, k, gamma, b, d = 4.913e-8, 5.174e-5, 1.273e-4, 8.681e-6, 4.340e-6, 1.250e-3

# Ensure results directory exists
os.makedirs("results", exist_ok=True)

# Run FDM solver
time, Ts, Ti, S = run_fdm(a, beta, k, gamma, b, d)

# Prepare training data
X_train, y_train, scaler = prepare_data(Ts, Ti, S)

# Save scaler
joblib.dump(scaler, "results/scaler.pkl")

# Initialize model
model = ODE_NeuralNetwork()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop
epochs = 5000
for epoch in range(epochs):
    optimizer.zero_grad()
    predictions = model(X_train)
    loss = criterion(predictions, y_train)
    loss.backward()
    optimizer.step()

    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")

# Save model
torch.save(model.state_dict(), "results/trained_model.pth")

# Save metrics
with open("results/metrics.txt", "w") as f:
    f.write(f"Final Loss: {loss.item()}\n")
    f.write(f"Epochs: {epochs}\n")
    f.write("Optimizer: Adam (lr=0.01)\n")
    f.write("Model: 2 hidden layers (64 neurons each, ReLU)\n")

print("✅ Training completed. Model + Scaler + Metrics saved.")

