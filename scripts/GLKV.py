import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

sys.path.insert(0, "src")

from plasticity.model import initialize_web, rates

# Parameters
N = 20
seed = 7
connection = 0.15
n_autotrophs = 4

b = 0.1
c = 0.01
H = 10.0
gamma = 1.0

epsilon = 0.0
T_END = 100000
threshold = 1e-6


autotroph, edges, y_0, env_strengths = initialize_web(
    seed, N, connection, n_autotrophs, b
)


env_strengths[:] = 0.0


sol = solve_ivp(
    rates,
    (0, T_END),
    y_0,
    args=(
        c, H, epsilon, 5, False,
        N, b, gamma, threshold,
        autotroph, edges, env_strengths
    ),
    method="LSODA",
    rtol=1e-8,
    atol=1e-11
)

if not sol.success:
    raise RuntimeError(sol.message)

X = sol.y[:N]
A = sol.y[N:]


M = np.zeros((N, N))

for k, (i, j) in enumerate(edges):
    M[i, j] = b * A[k, 0]
    M[j, i] = -A[k, 0]


for i in range(N):
    if autotroph[i]:
        M[i, i] = -1 / H


r = np.where(autotroph, 1.0 - c, -c)

# Identify surviving species
S = np.where(X[:, -1] > threshold)[0]


M_S = M[np.ix_(S, S)]
r_S = r[S]

#alculate analytical equilibrium
x_star = np.linalg.solve(M_S, -r_S)


x_numerical = X[S, -1]

RMSE = np.sqrt(np.mean((x_numerical - x_star)**2))

print("Surviving species:", S)
print("Number of survivors:", len(S))
print("Numerical populations:", x_numerical)
print("Analytical populations:", x_star)
print("RMSE:", RMSE)
print("Negative equilibrium populations:", np.sum(x_star < 0))
print("Maximum link change:", np.max(np.abs(A - A[:, [0]])))


plt.figure(figsize=(12, 7))

for k, i in enumerate(S):

    line, = plt.plot(
        sol.t, X[i],
        label=f"Species {i}"
    )

    plt.axhline(
        x_star[k],
        linestyle="--",
        color=line.get_color()
    )

plt.xlabel("Time")
plt.xscale("symlog", linthresh=1)
plt.ylabel("Population")
plt.title("Numerical vs Analytical Equilibrium | epsilon = 0")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()