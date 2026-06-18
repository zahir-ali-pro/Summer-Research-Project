
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# -----------------------------
# 1. Parameters
# -----------------------------

E = 100          # strike price
S0 = 100         # current stock price we care about

S_max = 300     # maximum stock price in the grid
M = 100         # number of stock price steps, larger = smaller dS

T = 1           # time to maturity, in years
N = 10000       # number of time steps, larger = smaller dt

r = 0.05        # risk-free interest rate
sigma = 0.2     # volatility

# -----------------------------
# 2. Step sizes
# -----------------------------

dS = S_max / M
dt = T / N

print("dS =", dS)
print("dt =", dt)

# -----------------------------
# 3. Stability check
# -----------------------------

# Approximate stability condition for explicit Black-Scholes FDM:
# dt < 1 / (sigma^2 * M^2)

stability_limit = 1 / (sigma**2 * M**2)

print("\nApproximate stability limit:", stability_limit)

if dt < stability_limit:
    print("Stability condition satisfied.")
else:
    print("Warning: dt may be too large. The explicit scheme may be unstable.")

# -----------------------------
# 4. Create stock and time grids
# -----------------------------

S = np.linspace(0, S_max, M + 1)
t = np.linspace(0, T, N + 1)

# V[i, k] approximates the option value at stock price S_i and time t_k
V = np.zeros((M + 1, N + 1))

# -----------------------------
# 5. Final condition at maturity
# -----------------------------

# European call payoff: C(S,T) = max(S - E, 0)
V[:, N] = np.maximum(S - E, 0)

# -----------------------------
# 6. Boundary conditions
# -----------------------------

# Boundary at S = 0
V[0, :] = 0

# Boundary at S = S_max
V[M, :] = S_max - E * np.exp(-r * (T - t))

# -----------------------------
# 7. Explicit finite difference method
# -----------------------------

# Work backwards in time
for k in range(N - 1, -1, -1):
    for i in range(1, M):
        a = 0.5 * dt * (sigma**2 * i**2 - r * i)
        b = 1 - dt * (sigma**2 * i**2 + r)
        c = 0.5 * dt * (sigma**2 * i**2 + r * i)

        V[i, k] = (
            a * V[i - 1, k + 1]
            + b * V[i, k + 1]
            + c * V[i + 1, k + 1]
        )

# -----------------------------
# 8. Display a readable table
# -----------------------------

# Choose selected time columns to display
selected_columns = [0, int(0.2*N), int(0.4*N), int(0.6*N), int(0.8*N), N]

# Choose selected stock rows to display
# Reversed order so that S=300 appears at the top and S=0 at the bottom,
# matching the stock-price axis in the presentation grid.
selected_rows = list(range(M, -1, -10))

V_table = pd.DataFrame(
    V[np.ix_(selected_rows, selected_columns)],
    index=[f"S={S[i]:.0f}" for i in selected_rows],
    columns=[f"t={t[k]:.1f}" for k in selected_columns]
)

V_table = V_table.round(4)

print("\nFinite difference grid table in intervals of S=30 and t=0.2:")
print(V_table)

# -----------------------------
# 9. Extract the option price today
# -----------------------------


price_today = np.interp(S0, S, V[:, 0])

print("\nFinite difference price at S0 =", S0, ":", round(price_today, 4))

i0 = int(S0 / dS) # To use later for the greeks


# -----------------------------
# 10. Plot option value today vs payoff at maturity
# -----------------------------

plt.figure(figsize=(8, 5))

plt.plot(S, V[:, 0], label="Finite difference price at t=0")
plt.plot(S, V[:, N], label="Payoff at maturity t=T", linestyle="--")

plt.xlabel("Stock price S")
plt.ylabel("Option value")
plt.title("European Call Option: Value Today vs Payoff at Expiry")
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# 11. Heatmap of the grid
# -----------------------------

plt.figure(figsize=(9, 5))

plt.imshow(V, aspect="auto", origin="lower", extent=[0, T, 0, S_max])
plt.colorbar(label="Option value")

plt.xlabel("Time t")
plt.ylabel("Stock price S")
plt.title("Finite Difference Grid for European Call Option")
plt.show()

# -----------------------------
# 12. Black-Scholes exact formula
# -----------------------------

def black_scholes_call(S0, E, T, r, sigma):
    d1 = (np.log(S0 / E) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    call_price = S0 * norm.cdf(d1) - E * np.exp(-r * T) * norm.cdf(d2)
    return call_price

bs_price = black_scholes_call(S0, E, T, r, sigma)

print("\nBlack-Scholes exact price:", round(bs_price, 4))
print("Finite difference price:", round(price_today, 4))
print("Absolute error:", round(abs(price_today - bs_price), 4))

# -----------------------------
# 13. Compare finite difference curve with Black-Scholes curve
# -----------------------------

# Avoid S = 0 in Black-Scholes because log(0) is undefined
S_positive = S[1:]

bs_curve = np.array([
    black_scholes_call(s, E, T, r, sigma)
    for s in S_positive
])

plt.figure(figsize=(8, 5))

plt.plot(S, V[:, 0], label="Finite difference price at t=0")
plt.plot(S_positive, bs_curve, label="Black-Scholes exact price", linestyle="--")

plt.xlabel("Stock price S")
plt.ylabel("Call option value")
plt.title("Finite Difference Price vs Black-Scholes Price")
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# 14. Greeks from the finite difference grid
# -----------------------------

# Delta and Gamma at S0, t=0
delta_fd = (V[i0 + 1, 0] - V[i0 - 1, 0]) / (2 * dS)

gamma_fd = (V[i0 + 1, 0] - 2 * V[i0, 0] + V[i0 - 1, 0]) / (dS ** 2)

print("\nFinite difference Delta at S0 =", S0, ":", round(delta_fd, 4))
print("Finite difference Gamma at S0 =", S0, ":", round(gamma_fd, 6))

# Delta curve across stock prices at t=0
delta_curve = np.zeros(M + 1)
delta_curve[1:M] = (V[2:M+1, 0] - V[0:M-1, 0]) / (2 * dS)

plt.figure(figsize=(8, 5))
plt.plot(S[1:M], delta_curve[1:M])

plt.xlabel("Stock price S")
plt.ylabel("Delta")
plt.title("Finite Difference Delta for European Call")
plt.grid(True)
plt.show()

# Gamma curve across stock prices at t=0
gamma_curve = np.zeros(M + 1)
gamma_curve[1:M] = (V[2:M+1, 0] - 2 * V[1:M, 0] + V[0:M-1, 0]) / (dS ** 2)

plt.figure(figsize=(8, 5))
plt.plot(S[1:M], gamma_curve[1:M])

plt.xlabel("Stock price S")
plt.ylabel("Gamma")
plt.title("Finite Difference Gamma for European Call")
plt.grid(True)
plt.show()

# -----------------------------
# 15. Function for convergence table and later real-stock use
# -----------------------------

def finite_difference_call_price(S0, E, S_max, M, T, N, r, sigma, return_grid=False):
    """
    Computes the European call option price using the explicit finite difference method.

    If return_grid=True, also returns the stock grid, time grid and full option value grid.
    """

    dS = S_max / M
    dt = T / N

    S = np.linspace(0, S_max, M + 1)
    t = np.linspace(0, T, N + 1)

    V = np.zeros((M + 1, N + 1))

    # Final condition at maturity
    V[:, N] = np.maximum(S - E, 0)

    # Boundary conditions
    V[0, :] = 0
    V[M, :] = S_max - E * np.exp(-r * (T - t))

    # Explicit finite difference method
    for k in range(N - 1, -1, -1):
        for i in range(1, M):
            a = 0.5 * dt * (sigma**2 * i**2 - r * i)
            b = 1 - dt * (sigma**2 * i**2 + r)
            c = 0.5 * dt * (sigma**2 * i**2 + r * i)

            V[i, k] = (
                a * V[i - 1, k + 1]
                + b * V[i, k + 1]
                + c * V[i + 1, k + 1]
            )

    # Interpolate to get price at S0
    price = np.interp(S0, S, V[:, 0])

    if return_grid:
        return price, dS, dt, S, t, V

    return price, dS, dt

# -----------------------------
# 16. Convergence table for real-data application
# -----------------------------

grid_sizes = [
    (20, 2000),
    (50, 5000),
    (100, 10000),
    (200, 20000)
]

bs_price = black_scholes_call(S0, E, T, r, sigma)

results = []

for M_test, N_test in grid_sizes:
    fd_price, dS_test, dt_test = finite_difference_call_price(
        S0, E, S_max, M_test, T, N_test, r, sigma
    )

    error = abs(fd_price - bs_price)

    stability_limit_test = 1 / (sigma**2 * M_test**2)
    stable = dt_test < stability_limit_test

    results.append([
        M_test,
        N_test,
        dS_test,
        dt_test,

        fd_price,
        bs_price,
        error
    ])

convergence_table = pd.DataFrame(
    results,
    columns=[
        "M",
        "N",
        "dS",
        "dt",

        "FDM Price",
        "BS Price",
        "Absolute Error"
    ]
)

convergence_table = convergence_table.round(6)

print("\nConvergence table:")
print(convergence_table)

# -----------------------------
# 17. Plot convergence error
# -----------------------------

plt.figure(figsize=(8, 5))

plt.plot(convergence_table["M"], convergence_table["Absolute Error"], marker="o")

plt.xlabel("Number of stock price steps M")
plt.ylabel("Absolute error")
plt.title("Convergence of Explicit Finite Difference Method")
plt.grid(True)
plt.show()