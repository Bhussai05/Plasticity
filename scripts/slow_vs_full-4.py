"""One full-vs-reduced comparison using the Plasticity repo's Eq. (5)."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plasticity.config import load_config
from plasticity.model import initialize_web, rates

EPSILON = 0.01
DT = 0.25              # Shared output spacing, not an internal solver step
RTOL, ATOL = 1e-8, 1e-11
BURN_IN = 1500.0       # Full run before choosing the starting web
T_END = 2500.0         # Time to compare after burn-in
N, N_AUTOTROPHS = 20, 5
N_LINKS = 10           # Plot this many links, ranked by full-model motion


def time_grid(end):
    return np.r_[np.arange(0.0, end, DT), end]


def integrate(rhs, initial, end, output_times):
    if end == 0:
        return initial[None, :].copy()
    sol = solve_ivp(rhs, (0.0, end), initial, method="DOP853",
                    t_eval=output_times, rtol=RTOL, atol=ATOL)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def main():
    if min(EPSILON, DT, T_END) <= 0 or BURN_IN < 0:
        raise ValueError("EPSILON, DT and T_END must be positive. BURN_IN may be zero.")
    cfg = load_config()
    b, c, H, gamma, cutoff = (
        cfg[key] for key in ("b", "c", "H", "gamma", "EXTINCTION_THRESHOLD")
    )
    plant, edges, y0, env = initialize_web(
        cfg["seed"], N, cfg["connection"], N_AUTOTROPHS, b
    )
    # Repo Eq. (5), clipping off, extra environmental competition off.
    args = (c, H, EPSILON, 5, False, N, b, gamma, cutoff,
            plant, edges, np.zeros_like(env))

    def full_rhs(t, y):
        return rates(t, y, *args)

    checkpoint = integrate(full_rhs, y0, BURN_IN, [BURN_IN])[-1]
    A0 = checkpoint[N:]
    pred, prey = np.asarray(edges, dtype=int).reshape(-1, 2).T
    r = np.where(plant, 1 - c, -c)
    logistic = np.diag(np.where(plant, -1 / H, 0.0))

    def build_B(A):
        B = logistic.copy()
        B[pred, prey] = b * A
        B[prey, pred] = -A
        return B

    # Prune species still > cutoff in the full ODE only because their links
    # collapsed and they are mid-extinction at A0.
    alive = checkpoint[:N] > cutoff
    B0 = build_B(A0)
    while np.any(alive):
        idx_alive = np.flatnonzero(alive)
        B_sub = B0[np.ix_(alive, alive)]

        # Drop any species whose active interaction row has underflowed to ~0
        row_norms = np.linalg.norm(B_sub, axis=1)
        if np.any(row_norms < 1e-14):
            worst = idx_alive[np.argmin(row_norms)]
            print(f"Dropping uncoupled/starving species {worst}: "
                  f"X_full={checkpoint[worst]:.3e}, row_norm={row_norms.min():.3e}")
            alive[worst] = False
            continue

        try:
            x0 = np.linalg.solve(B_sub, -r[alive])
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular survivor Jacobian at BURN_IN.") from exc

        if np.all(x0 > cutoff):
            break
        worst = idx_alive[np.argmin(x0)]
        print(f"Dropping mid-extinction species {worst}: "
              f"X_full={checkpoint[worst]:.3e}, X*={x0.min():.3e}")
        alive[worst] = False

    if not np.any(alive):
        raise ValueError("No feasible surviving species at BURN_IN.")

    live = np.flatnonzero(alive[pred] & alive[prey])
    if not len(live):
        raise ValueError("No surviving feeding links at BURN_IN.")

    def equilibrium(A):
        B = build_B(A)
        try:
            x = np.linalg.solve(B[np.ix_(alive, alive)], -r[alive])
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular Jacobian B_alive.") from exc
        if np.any(x <= cutoff):
            idx_alive = np.flatnonzero(alive)
            worst = idx_alive[np.argmin(x)]
            raise ValueError(
                f"Feasibility lost: species {worst} reached X*={x.min():.3e} <= {cutoff}. "
                "Try a smaller EPSILON, another BURN_IN, or shorter T_END."
            )
        X = np.zeros(N)
        X[alive] = x
        return X

    def slow_rhs(t, A):
        return full_rhs(t, np.r_[equilibrium(A), A])[N:]

    time = time_grid(T_END)
    full = integrate(full_rhs, checkpoint, T_END, time)
    if np.any(full[:, :N][:, alive] <= cutoff):
        raise ValueError("A surviving species went extinct during comparison. Shorten T_END.")
    slow = integrate(slow_rhs, A0, T_END, time)

    full_m, slow_m = b * full[:, N:], b * slow
    diff = full_m[:, live] - slow_m[:, live]
    print(f"{alive.sum()}/{N} survivors, {len(live)} links, RMS link error = "
          f"{np.sqrt(np.mean(diff**2)):.6g}")
    chosen = live[np.argsort(-np.ptp(full_m[:, live], axis=0))[:N_LINKS]]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for k in chosen:
        line, = ax.plot(time, full_m[:, k], label=f"{pred[k]} eats {prey[k]}")
        ax.plot(time, slow_m[:, k], "--", color=line.get_color())
    ax.set(title=f"Full (solid) vs. reduced (dashed) | DOP853, ε={EPSILON:g}",
           xlabel="Time after burn-in", ylabel=r"Predator-gain weight $M_{ij}=b\,a_{ij}$")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.savefig("slow_vs_full.png", dpi=180)
    plt.show()


if __name__ == "__main__":
    main()