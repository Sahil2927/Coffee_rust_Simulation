import torch
import matplotlib.pyplot as plt
import joblib
import os
from fdm_solver import run_fdm
from nn_model import ODE_NeuralNetwork
from utils import prepare_data

# Ensure results directory exists
os.makedirs("results", exist_ok=True)

# Load scaler and trained model
scaler = joblib.load("results/scaler.pkl")
model = ODE_NeuralNetwork()
model.load_state_dict(torch.load("results/trained_model.pth"))
model.eval()

# Parameters
a, beta, k, gamma, b, d = 4.913e-8, 5.174e-5, 1.273e-4, 8.681e-6, 4.340e-6, 1.250e-3

# Run FDM solver
time, Ts, Ti, S = run_fdm(a, beta, k, gamma, b, d)

# Prepare scaled input
X_train, _, _ = prepare_data(Ts, Ti, S)

# Get predictions
with torch.no_grad():
    predictions = model(X_train).numpy()
predictions = scaler.inverse_transform(predictions)

# Plot results
plt.figure(figsize=(10, 5))
plt.plot(time[:-1], Ts[:-1], 'g--', label="FDM Susceptible Trees")
plt.plot(time[:-1], predictions[:, 0], 'g', label="NN Susceptible Trees")

plt.plot(time[:-1], Ti[:-1], 'r--', label="FDM Infected Trees")
plt.plot(time[:-1], predictions[:, 1], 'r', label="NN Infected Trees")

plt.plot(time[:-1], S[:-1], 'b--', label="FDM Snails")
plt.plot(time[:-1], predictions[:, 2], 'b', label="NN Snails")

plt.xlabel("Time (hours)")
plt.ylabel("Population")
plt.title("Neural Network vs Finite Difference Method")
plt.legend()
plt.grid()
plt.savefig("results/population_dynamics.png")
plt.show()

print("✅ Plot saved in results/population_dynamics.png")

