import numpy as np

def run_fdm(a, beta, k, gamma, b, d, Ts0=1000, Ti0=500, S0=650, dt=1, num_steps=720):
    """Forward Euler finite difference solver for the coffee rust model."""
    
    Ts = np.zeros(num_steps + 1)
    Ti = np.zeros(num_steps + 1)
    S = np.zeros(num_steps + 1)
    time = np.arange(0, num_steps + 1, dt)

    Ts[0], Ti[0], S[0] = Ts0, Ti0, S0

    for n in range(num_steps):
        Ts[n + 1] = Ts[n] + dt * (a * Ts[n] - beta * Ts[n] * Ti[n] + k * S[n] * Ti[n])
        Ti[n + 1] = Ti[n] + dt * (beta * Ts[n] * Ti[n] - k * S[n] * Ti[n] - gamma * Ti[n])
        S[n + 1] = S[n] + dt * (b * S[n] * Ti[n] - d * S[n])

    return time, Ts, Ti, S
