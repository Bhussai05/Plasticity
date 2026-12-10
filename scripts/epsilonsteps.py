
from datetime import datetime
from pathlib import Path
import sys

from scipy.integrate import solve_ivp
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from plasticity.config import load_config
from plasticity.model import initialize_web, rates
from plasticity.plotting import plot_results
from run_2004 import _solver_with_progress


def main():
    config = load_config()

    # Initialize the network exactly once.
    autotroph, edges, state, env_strengths = initialize_web(
        config["seed"],
        config["N"],
        config["connection"],
        config["n_autotrophs"],
        config["b"],
    )

    equation = config["EVOLUTION_EQUATION"]
    clip_links = config["CLIP_LINKS"]
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config["DESKTOP_PATH"].mkdir(parents=True, exist_ok=True)

    for stage, epsilon in enumerate(config["EPSILON_SCHEDULE"], start=1):
        epsilon = float(epsilon)
        stage_config = dict(config, epsilon=epsilon)

        with tqdm(
            total=config["T_END"],
            desc=f"Stage {stage}: epsilon={epsilon:g}",
            unit="sim-t",
        ) as bar:
            sol = solve_ivp(
                rates,
                (0.0, config["T_END"]),
                state.copy(),
                args=(
                    config["c"], config["H"], epsilon,
                    equation, clip_links,
                    config["N"], config["b"], config["gamma"],
                    config["EXTINCTION_THRESHOLD"],
                    autotroph, edges, env_strengths,
                ),
                method=_solver_with_progress(config["METHOD"], bar),
                rtol=config["RTOL"],
                atol=config["ATOL"],
                max_step=config["MAX_STEP"],
            )

        if not sol.success:
            raise RuntimeError(
                f"Stage {stage}, epsilon={epsilon:g}: {sol.message}"
            )

        # The next stage starts from these populations AND links.
        state = sol.y[:, -1].copy()

        alive = state[:config["N"]] > config["EXTINCTION_THRESHOLD"]
        plants = int((alive & autotroph).sum())
        animals = int((alive & ~autotroph).sum())

        ratio = (
            f"{plants / animals:.6g}"
            if animals
            else ("inf" if plants else "undefined")
        )
        summary = (
            f"Stage {stage}; epsilon={epsilon:g}\n"
            f"Surviving autotrophs: {plants}; heterotrophs: {animals}\n"
            f"Autotroph:heterotroph ratio: {plants}:{animals} ({ratio})"
        )

        plot_results(
            sol,
            stage_config,
            autotroph,
            edges,
            equation,
            clip_links,
            True,
            f"{run_stamp}_stage{stage:02d}_eps{epsilon:g}",
            species_summary=summary,
        )


if __name__ == "__main__":
    main()