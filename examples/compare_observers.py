"""
Comparison of parameter estimation: baseline_observer vs flow_decomposition_observer.

This script uses the macrocalib package (Sampler, training_pipeline) to run the
full SBI pipeline twice — once with each observer — and compares the resulting
posterior distributions using the actual ABM.

Each simulation is executed sequentially via sampler.simple_run (single-process),
making the script easier to debug and profile than the parallel version.

It demonstrates that the flow_decomposition_observer produces a tighter posterior
that correctly separates labour market parameters which are non-identifiable
under the baseline_observer.

Pipeline (for each observer):
    1. Define a configuration_updater that maps θ → SimulationConfiguration
    2. Define a prior_sampler that samples θ from a prior distribution
    3. Instantiate a Sampler with the observer
    4. Run ABM simulations sequentially via sampler.simple_run
    5. Collect (θ, x) pairs and convert to tensors
    6. Train SNPE posterior via training_pipeline
    7. Sample from posterior conditioned on observed data
    8. Compare posterior concentration and correlations

Usage:
    conda run -n abms python examples/compare_observers.py \
        --pickle_path /path/to/processed_data.pkl

    Optional arguments:
        --n_simulations     Total number of ABM simulations (default: 500)
        --n_posterior       Posterior samples to draw (default: 10000)
        --countries         Comma-separated country codes (default: all in pickle)
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch

from macrocalib.sampler import Sampler
from macrocalib.training.train import training_pipeline
from macrocalib.observers.labour_market import (
    baseline_observer,
    flow_decomposition_observer,
    FLOW_OBSERVER_NAMES,
    STOCK_INDICES,
    FLOW_INDICES,
)

# ============================================================================
# PARAMETER NAMES AND PRIOR BOUNDS
# ============================================================================

PARAM_NAMES = [
    "random_firing_probability",
    "individuals_quitting_temperature",
    "hiring_speed",
]

PRIOR_BOUNDS = np.array([
    [0.002, 0.03],   # random_firing_probability
    [0.1, 1.2],      # individuals_quitting_temperature
    [0.5, 1.0],      # hiring_speed
])

# "True" parameter vector used to generate the synthetic observed data
THETA_TRUE = np.array([0.012, 0.6, 0.82])


# ============================================================================
# PRIOR SAMPLER (satisfies the macrocalib PriorSampler protocol)
# ============================================================================

def prior_sampler(n: int) -> np.ndarray:
    """
    Sample n parameter vectors from a uniform prior.

    Returns
    -------
    np.ndarray, shape (n, 3)
        Each row is [random_firing_probability,
                     individuals_quitting_temperature,
                     hiring_speed].
    """
    return np.column_stack([
        np.random.uniform(PRIOR_BOUNDS[i, 0], PRIOR_BOUNDS[i, 1], size=n)
        for i in range(len(PRIOR_BOUNDS))
    ])


# ============================================================================
# CONFIGURATION UPDATER (maps θ → SimulationConfiguration)
# ============================================================================

def configuration_updater(base_config, theta: np.ndarray):
    """
    Update the SimulationConfiguration with a new parameter vector.

    Maps θ = [random_firing_probability, quitting_temperature, hiring_speed]
    to the labour market clearing parameters in each country's configuration.
    """
    config = copy.deepcopy(base_config)

    for country_name in config.country_configurations:
        clearing_params = (
            config.country_configurations[country_name]
            .labour_market.functions.clearing.parameters
        )
        clearing_params["random_firing_probability"] = float(theta[0])
        clearing_params["individuals_quitting_temperature"] = float(theta[1])
        clearing_params["individuals_quitting"] = True
        clearing_params["hiring_speed"] = float(theta[2])

    return config


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_pipeline(
    pickle_path: str,
    n_simulations: int = 500,
    n_posterior: int = 10_000,
    country_conf_path: str | None = None,
    countries: list[str] | None = None,
):
    """
    Run the full comparison using the ABM via macrocalib.

    Each ABM run is executed sequentially with sampler.simple_run, which
    instantiates one model and reuses it across all θ samples.

    Steps for each observer (baseline / flow_decomposition):
        1. Sampler.default()         → load data, build config, create sampler
        2. sample θ from prior, loop simple_run → collect (θ, x) pairs
        3. convert to tensors, filter invalid rows
        4. training_pipeline()       → train SNPE density estimator → posterior
        5. sampler.simple_run(θ*)    → reference ABM run with known true params
        6. posterior.sample()        → draw from p(θ | y_obs)
    """
    print("=" * 72)
    print("ABM COMPARISON: baseline_observer vs flow_decomposition_observer")
    print("=" * 72)
    print(f"  Pickle:           {pickle_path}")
    print(f"  Total simulations: {n_simulations}")
    print(f"  Posterior draws:   {n_posterior}")
    print(f"  True θ*:          {dict(zip(PARAM_NAMES, THETA_TRUE))}")
    print()

    results = {}

    for observer_name, observer_fn in [
        ("baseline", baseline_observer),
        ("flow_decomposition", flow_decomposition_observer),
    ]:
        print(f"\n{'─' * 72}")
        print(f"Pipeline: {observer_name}_observer")
        print(f"{'─' * 72}")

        # ------------------------------------------------------------------
        # Step 1: Create Sampler
        # ------------------------------------------------------------------
        sampler_kwargs = dict(
            configuration_updater=configuration_updater,
            observer=observer_fn,
            pickle_path=pickle_path,
        )
        if country_conf_path is not None:
            sampler_kwargs["country_conf_path"] = country_conf_path
        if countries is not None:
            sampler_kwargs["countries"] = countries

        sampler = Sampler.default(**sampler_kwargs)

        # ------------------------------------------------------------------
        # Step 2: Sequential ABM simulations via simple_run
        # ------------------------------------------------------------------
        print(f"\n  Step 1/5: Sampling {n_simulations} θ from prior "
              f"and running ABM sequentially...")

        thetas = prior_sampler(n_simulations)
        simulations = []

        # Instantiate the model once and reuse it for every run
        model = sampler.instantiate_model()

        for idx in range(n_simulations):
            sim = sampler.simple_run(thetas[idx], model=model)
            x_i = observer_fn(sim)
            simulations.append(x_i)

            if (idx + 1) % max(1, n_simulations // 10) == 0:
                print(f"    ... completed {idx + 1}/{n_simulations}")

        # ------------------------------------------------------------------
        # Step 3: Convert to tensors
        # ------------------------------------------------------------------
        print(f"  Step 2/5: Processing simulation results...")
        x = torch.tensor(np.stack(simulations), dtype=torch.float32)
        theta = torch.tensor(thetas, dtype=torch.float32)

        # Filter NaN / Inf rows (failed simulations)
        valid_mask = torch.isfinite(x).all(dim=1)
        x = x[valid_mask]
        theta = theta[valid_mask]
        print(f"    Valid simulations: {x.shape[0]} / {n_simulations}")
        print(f"    Observables per simulation: {x.shape[1]}")
        print(f"    Parameters per simulation:  {theta.shape[1]}")

        # ------------------------------------------------------------------
        # Step 4: Train SNPE posterior
        # ------------------------------------------------------------------
        print(f"  Step 3/5: Training SNPE posterior...")
        posterior = training_pipeline(x, theta)

        # ------------------------------------------------------------------
        # Step 5: Generate observed data from a reference ABM run
        # ------------------------------------------------------------------
        print(f"  Step 4/5: Running reference ABM with θ* = {THETA_TRUE}...")
        ref_model = sampler.simple_run(THETA_TRUE, model=model)
        x_observed = observer_fn(ref_model)
        x_obs_tensor = torch.tensor(x_observed, dtype=torch.float32)

        print(f"    Observed vector ({observer_name}): {x_observed}")

        # ------------------------------------------------------------------
        # Step 6: Sample from posterior
        # ------------------------------------------------------------------
        print(f"  Step 5/5: Sampling {n_posterior} draws from posterior p(θ|y_obs)...")
        posterior_samples = posterior.sample(
            (n_posterior,), x=x_obs_tensor
        ).numpy()

        results[observer_name] = {
            "posterior_samples": posterior_samples,
            "x_observed": x_observed,
        }

        # Print summary
        print(f"\n  Posterior summary ({observer_name}_observer):")
        for i, name in enumerate(PARAM_NAMES):
            mean = np.mean(posterior_samples[:, i])
            std = np.std(posterior_samples[:, i])
            print(f"    {name:>35s}: {mean:.4f} ± {std:.4f}  (true: {THETA_TRUE[i]:.4f})")

    # ------------------------------------------------------------------
    # Compare and plot
    # ------------------------------------------------------------------
    compare_posteriors(
        results["baseline"]["posterior_samples"],
        results["flow_decomposition"]["posterior_samples"],
        THETA_TRUE,
    )


# ============================================================================
# COMPARISON AND VISUALISATION
# ============================================================================

def compare_posteriors(
    posterior_baseline: np.ndarray,
    posterior_flow: np.ndarray,
    theta_true: np.ndarray,
):
    """Compare and visualise the two posteriors."""

    print()
    print("=" * 72)
    print("POSTERIOR COMPARISON")
    print("=" * 72)
    print()
    print(f"{'Parameter':>35s} | {'True':>7s} | "
          f"{'Baseline':>18s} | {'Flow Decomp.':>18s} | {'Improvement':>12s}")
    print("─" * 100)

    for i, name in enumerate(PARAM_NAMES):
        mean_b = np.mean(posterior_baseline[:, i])
        std_b = np.std(posterior_baseline[:, i])
        mean_f = np.mean(posterior_flow[:, i])
        std_f = np.std(posterior_flow[:, i])
        improvement = (1 - std_f / std_b) * 100 if std_b > 0 else 0

        print(
            f"{name:>35s} | {theta_true[i]:7.4f} | "
            f"{mean_b:7.4f} ± {std_b:.4f} | "
            f"{mean_f:7.4f} ± {std_f:.4f} | "
            f"{improvement:+10.1f}%"
        )

    # Posterior correlations
    print()
    for label, samples in [("Baseline", posterior_baseline), ("Flow Decomp.", posterior_flow)]:
        corr = np.corrcoef(samples.T)
        print(f"  Posterior correlations ({label}):")
        print(f"    firing_prob ↔ quit_temp:    r = {corr[0, 1]:+.3f}")
        print(f"    firing_prob ↔ hiring_speed: r = {corr[0, 2]:+.3f}")
        print(f"    quit_temp   ↔ hiring_speed: r = {corr[1, 2]:+.3f}")
        print()

    # Generate figures (one per plot)
    plot_comparison(posterior_baseline, posterior_flow, theta_true)


def plot_comparison(
    posterior_baseline: np.ndarray,
    posterior_flow: np.ndarray,
    theta_true: np.ndarray,
):
    """Generate one standalone figure per plot (6 total)."""
    out_dir = Path(__file__).parent
    color_baseline = "#D6604D"
    color_flow = "#2166AC"

    # --- Marginal posterior histograms (one per parameter) ---
    for i, name in enumerate(PARAM_NAMES):
        fig, ax = plt.subplots(figsize=(5, 4))
        bins = np.linspace(PRIOR_BOUNDS[i, 0], PRIOR_BOUNDS[i, 1], 40)

        ax.hist(posterior_baseline[:, i], bins=bins, density=True,
                alpha=0.5, color=color_baseline, label="Baseline",
                edgecolor="white", linewidth=0.5)
        ax.hist(posterior_flow[:, i], bins=bins, density=True,
                alpha=0.5, color=color_flow, label="Flow Decomp.",
                edgecolor="white", linewidth=0.5)
        ax.axvline(theta_true[i], color="black", linestyle="--",
                   linewidth=2, label=r"True $\theta^*$")
        ax.set_xlabel(name, fontsize=11)
        ax.set_ylabel("Posterior Density", fontsize=11)
        ax.legend(fontsize=9)
        plt.tight_layout()

        fname = f"marginal_{name}"
        fig.savefig(out_dir / f"{fname}.png",
                    dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(out_dir / f"{fname}.pdf",
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  Saved: examples/{fname}.png / .pdf")

    # --- Pairwise scatter plots (one per pair) ---
    pairs = [(0, 1), (0, 2), (1, 2)]
    for i, j in pairs:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(posterior_baseline[:, i], posterior_baseline[:, j],
                   alpha=0.3, s=8, color=color_baseline, label="Baseline")
        ax.scatter(posterior_flow[:, i], posterior_flow[:, j],
                   alpha=0.3, s=8, color=color_flow, label="Flow Decomp.")
        ax.scatter([theta_true[i]], [theta_true[j]], marker="*", s=300,
                   color="black", zorder=10, label=r"True $\theta^*$",
                   edgecolors="white", linewidths=0.5)
        ax.set_xlabel(PARAM_NAMES[i], fontsize=11)
        ax.set_ylabel(PARAM_NAMES[j], fontsize=11)
        ax.legend(fontsize=9, markerscale=2)
        plt.tight_layout()

        fname = f"scatter_{PARAM_NAMES[i]}_vs_{PARAM_NAMES[j]}"
        fig.savefig(out_dir / f"{fname}.png",
                    dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(out_dir / f"{fname}.pdf",
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  Saved: examples/{fname}.png / .pdf")


# ============================================================================
# MAIN
# ============================================================================

def main(path, countries1):

    pickle_path = path

    parser = argparse.ArgumentParser(
        description="Compare baseline vs flow_decomposition observer using the ABM."
    )
    parser.add_argument(
        "--n_simulations", type=int, default=500,
        help="Total number of sequential ABM simulations (default: 500).",
    )
    parser.add_argument(
        "--n_posterior", type=int, default=10_000,
        help="Number of posterior samples to draw (default: 10000).",
    )
    args = parser.parse_args()

    countries = countries1 if countries1 else None

    run_pipeline(
        pickle_path=pickle_path,
        n_simulations=args.n_simulations,
        n_posterior=args.n_posterior,
        country_conf_path=None,
        countries=countries,
    )


if __name__ == "__main__":
    # pickle_path = "macro_data/processed_data.pkl"
    # Build the path to the pickle file based on the current user's home directory
    #Read username during runtime
    import getpass
    username = getpass.getuser()
    pickle_path = f"/home/{username}/code/oxford/MACROABM/dev/output/processed_data_main_seed.pkl"

    countries = ["GBR", "FRA"]


    main(pickle_path, countries)
