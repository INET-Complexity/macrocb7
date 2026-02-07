"""
Comparison of parameter estimation: baseline_observer vs flow_decomposition_observer.

This script uses the macrocalib package (Sampler, process_runs, training_pipeline)
to run the full SBI pipeline twice — once with each observer — and compares the
resulting posterior distributions.

It demonstrates that the flow_decomposition_observer produces a tighter posterior
that correctly separates labour market parameters which are non-identifiable
under the baseline_observer.

Pipeline (for each observer):
    1. Define a configuration_updater that maps θ → SimulationConfiguration
    2. Define a prior_sampler that samples θ from a prior distribution
    3. Instantiate a Sampler with the observer
    4. Run parallel simulations via sampler.parallel_run
    5. Convert results to tensors via process_runs
    6. Train SNPE posterior via training_pipeline
    7. Sample from posterior conditioned on observed data
    8. Compare posterior concentration and correlations

Usage:
    conda run -n abms python examples/compare_observers.py --pickle_path path/to/data.pkl

    If no pickle_path is provided, the script runs in demo mode using a
    lightweight surrogate simulator that does not require the full macromodel.
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# Attempt to import the full macrocalib pipeline
# ============================================================================

try:
    import torch
    from sbi.inference import SNPE
    from sbi.utils import BoxUniform

    SBI_AVAILABLE = True
except (ImportError, AttributeError):
    SBI_AVAILABLE = False

try:
    from macrocalib.sampler import Sampler, process_runs
    from macrocalib.training.train import training_pipeline
    from macrocalib.observers.labour_market import (
        baseline_observer,
        flow_decomposition_observer,
        FLOW_OBSERVER_NAMES,
        STOCK_INDICES,
        FLOW_INDICES,
    )

    MACROCALIB_AVAILABLE = True
except ImportError:
    MACROCALIB_AVAILABLE = False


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


def prior_sampler(n: int) -> np.ndarray:
    """
    Sample n parameter vectors from the prior.
    Compatible with the macrocalib PriorSampler protocol.
    """
    return np.column_stack([
        np.random.uniform(PRIOR_BOUNDS[i, 0], PRIOR_BOUNDS[i, 1], size=n)
        for i in range(len(PRIOR_BOUNDS))
    ])


# ============================================================================
# FULL MACROMODEL MODE
# ============================================================================

def configuration_updater(base_config, theta: np.ndarray):
    """
    Update the SimulationConfiguration with a new parameter vector.

    Maps θ = [random_firing_probability, quitting_temperature, hiring_speed]
    to the labour market clearing parameters in each country's configuration.

    Compatible with macrocalib.sampler.Sampler.configuration_updater.
    """
    config = copy.deepcopy(base_config)

    for country_name in config.country_configurations:
        clearing_params = (
            config.country_configurations[country_name]
            .labour_market.clearing.parameters
        )
        clearing_params["random_firing_probability"] = float(theta[0])
        clearing_params["individuals_quitting_temperature"] = float(theta[1])
        clearing_params["individuals_quitting"] = True
        clearing_params["hiring_speed"] = float(theta[2])

    return config


def run_full_pipeline(pickle_path: str, n_runs_per_core: int = 50):
    """
    Run the full comparison using the macromodel via macrocalib.

    This is the production version that uses:
        - macrocalib.sampler.Sampler for parallel simulation
        - macrocalib.sampler.process_runs to convert results to tensors
        - macrocalib.training.training_pipeline for SNPE posterior estimation
        - macrocalib.observers.baseline_observer vs flow_decomposition_observer
    """
    print("=" * 72)
    print("FULL MACROMODEL COMPARISON: baseline vs flow_decomposition observer")
    print("=" * 72)
    print()

    results = {}

    for observer_name, observer_fn in [
        ("baseline", baseline_observer),
        ("flow_decomposition", flow_decomposition_observer),
    ]:
        print(f"\n{'─' * 72}")
        print(f"Pipeline: {observer_name}_observer")
        print(f"{'─' * 72}")

        # Step 1: Create Sampler with this observer
        # Uses Sampler.default which loads data from pickle and creates config
        sampler = Sampler.default(
            configuration_updater=configuration_updater,
            observer=observer_fn,
            pickle_path=pickle_path,
        )

        # Step 2: Run parallel simulations
        # sampler.parallel_run returns list of dicts with "thetas" and "simulations"
        print(f"\nStep 1: Sampling from prior and running simulations...")
        runs = sampler.parallel_run(
            n_runs=n_runs_per_core,
            prior_sampler=prior_sampler,
        )

        # Step 3: Convert to tensors
        # process_runs: list[dict] -> (x: Tensor, theta: Tensor)
        print(f"Step 2: Processing simulation results...")
        x, theta = process_runs(runs)
        print(f"  Simulations: {x.shape[0]} samples, {x.shape[1]} observables")
        print(f"  Parameters:  {theta.shape[0]} samples, {theta.shape[1]} params")

        # Step 4: Train SNPE posterior
        # training_pipeline: (x, theta) -> Posterior
        print(f"Step 3: Training SNPE posterior...")
        posterior = training_pipeline(x, theta)

        # Step 5: Generate observed data from a reference simulation
        # Run one simulation with known "true" parameters
        theta_true = np.array([0.012, 0.6, 0.82])
        print(f"Step 4: Running reference simulation with θ* = {theta_true}...")
        ref_model = sampler.simple_run(theta_true)
        x_observed = observer_fn(ref_model)
        x_obs_tensor = torch.tensor(x_observed, dtype=torch.float32)

        # Step 6: Sample from posterior
        print(f"Step 5: Sampling from posterior p(θ|y_obs)...")
        posterior_samples = posterior.sample(
            (10_000,), x=x_obs_tensor
        ).numpy()

        results[observer_name] = {
            "posterior_samples": posterior_samples,
            "x_observed": x_observed,
            "theta_true": theta_true,
        }

        # Print summary
        print(f"\n  Posterior summary for {observer_name}_observer:")
        for i, name in enumerate(PARAM_NAMES):
            mean = np.mean(posterior_samples[:, i])
            std = np.std(posterior_samples[:, i])
            print(f"    {name:>35s}: {mean:.4f} ± {std:.4f}  (true: {theta_true[i]:.4f})")

    # Step 7: Compare and plot
    compare_posteriors(
        results["baseline"]["posterior_samples"],
        results["flow_decomposition"]["posterior_samples"],
        results["baseline"]["theta_true"],
    )


# ============================================================================
# DEMO MODE (surrogate simulator, no macromodel dependency)
# ============================================================================

def simulate_surrogate(theta: np.ndarray, seed: int = 42) -> dict:
    """Lightweight surrogate of the ABM labour market."""
    np.random.seed(seed)
    n_workers, n_periods = 10_000, 60
    n_employed = int(n_workers * 0.95)
    n_unemployed = n_workers - n_employed

    unemployment_rate = np.zeros(n_periods)
    gross_hires = np.zeros(n_periods)
    voluntary_quits = np.zeros(n_periods)
    random_firings = np.zeros(n_periods)
    total_separations = np.zeros(n_periods)
    n_employed_series = np.zeros(n_periods)

    for t in range(n_periods):
        unemployment_rate[t] = n_unemployed / n_workers
        n_employed_series[t] = n_employed

        n_random_fired = np.random.binomial(n_employed, theta[0])
        random_firings[t] = n_random_fired

        quit_prob = 1 - np.exp(-theta[1] * 0.1)
        n_quit = np.random.binomial(max(n_employed - n_random_fired, 0), quit_prob)
        voluntary_quits[t] = n_quit

        total_separations[t] = n_random_fired + n_quit
        n_employed -= (n_random_fired + n_quit)
        n_unemployed += (n_random_fired + n_quit)

        desired = int(n_workers * 0.95)
        vacancies = max(0, desired - n_employed)
        n_hired = int(min(n_unemployed, vacancies) * theta[2])
        gross_hires[t] = n_hired
        n_employed += n_hired
        n_unemployed -= n_hired

    return {
        "unemployment_rate": unemployment_rate,
        "gross_hires": gross_hires,
        "voluntary_quits": voluntary_quits,
        "random_firings": random_firings,
        "total_separations": total_separations,
        "n_employed": n_employed_series,
    }


def surrogate_baseline(results: dict) -> np.ndarray:
    """Mirrors baseline_observer: aggregate stocks only."""
    burn = 30
    u = results["unemployment_rate"][burn:]
    return np.array([
        np.mean(u),
        np.std(u),
        np.corrcoef(u[:-1], u[1:])[0, 1],
    ])


def surrogate_flow(results: dict) -> np.ndarray:
    """Mirrors flow_decomposition_observer: stocks + flows."""
    burn = 30
    u = results["unemployment_rate"][burn:]
    n_emp = np.where(results["n_employed"][burn:] > 0, results["n_employed"][burn:], 1.0)

    return np.array([
        # Stocks
        np.mean(u),
        np.std(u),
        np.corrcoef(u[:-1], u[1:])[0, 1],
        # Flow rates
        np.mean(results["gross_hires"][burn:] / n_emp),
        np.mean(results["total_separations"][burn:] / n_emp),
        np.mean(results["voluntary_quits"][burn:] / n_emp),
        np.mean(results["random_firings"][burn:] / n_emp),
        # Diagnostic ratio
        np.sum(results["voluntary_quits"][burn:]) / max(np.sum(results["random_firings"][burn:]), 1.0),
    ])


BASELINE_NAMES = ["u_mean", "u_std", "u_autocorr"]
FLOW_NAMES = [
    "u_mean", "u_std", "u_autocorr",
    "hiring_rate", "separation_rate",
    "quit_rate", "firing_rate",
    "quit_fire_ratio",
]


def run_demo_with_sbi(n_simulations: int = 10_000):
    """
    Demo mode using the surrogate simulator + sbi SNPE.
    Follows the same pipeline structure as the full macromodel:

        prior_sampler -> simulator -> process_runs -> training_pipeline -> posterior
    """
    print("=" * 72)
    print("DEMO MODE: surrogate simulator + sbi SNPE")
    print("  (same pipeline structure as macrocalib)")
    print("=" * 72)

    theta_true = np.array([0.012, 0.6, 0.82])
    print(f"\nTrue parameters: {dict(zip(PARAM_NAMES, theta_true))}")

    sbi_prior = BoxUniform(
        low=torch.tensor(PRIOR_BOUNDS[:, 0], dtype=torch.float32),
        high=torch.tensor(PRIOR_BOUNDS[:, 1], dtype=torch.float32),
    )

    results = {}

    for observer_name, observer_fn, obs_names in [
        ("baseline", surrogate_baseline, BASELINE_NAMES),
        ("flow_decomposition", surrogate_flow, FLOW_NAMES),
    ]:
        print(f"\n{'─' * 72}")
        print(f"Pipeline: {observer_name}_observer ({len(obs_names)} observables)")
        print(f"{'─' * 72}")

        # Step 1: Sample from prior and simulate (mirrors sampler.parallel_run)
        print(f"  Step 1/4: Sampling θ from prior and running simulations...")
        thetas = prior_sampler(n_simulations)
        simulations = []
        for i in range(n_simulations):
            sim_result = simulate_surrogate(thetas[i], seed=i)
            simulations.append(observer_fn(sim_result))
        simulations = np.array(simulations)

        # Step 2: Convert to tensors (mirrors process_runs)
        print(f"  Step 2/4: Converting to tensors...")
        theta_tensor = torch.tensor(thetas, dtype=torch.float32)
        x_tensor = torch.tensor(simulations, dtype=torch.float32)

        # Filter out NaN simulations
        valid = ~torch.any(torch.isnan(x_tensor), dim=1)
        theta_tensor = theta_tensor[valid]
        x_tensor = x_tensor[valid]
        print(f"    {valid.sum().item()}/{n_simulations} valid simulations")

        # Step 3: Train SNPE posterior (mirrors training_pipeline)
        print(f"  Step 3/4: Training SNPE posterior...")
        inference = SNPE(prior=sbi_prior)
        inference = inference.append_simulations(theta_tensor, x_tensor)
        density_estimator = inference.train()
        posterior = inference.build_posterior(density_estimator)

        # Step 4: Sample from posterior (mirrors posterior.sample)
        print(f"  Step 4/4: Sampling from posterior p(θ|y_obs)...")
        true_result = simulate_surrogate(theta_true, seed=999)
        x_obs = torch.tensor(observer_fn(true_result), dtype=torch.float32)
        posterior_samples = posterior.sample((10_000,), x=x_obs).numpy()

        results[observer_name] = {
            "posterior_samples": posterior_samples,
            "theta_true": theta_true,
        }

        print(f"\n  Posterior summary ({observer_name}):")
        for i, name in enumerate(PARAM_NAMES):
            mean = np.mean(posterior_samples[:, i])
            std = np.std(posterior_samples[:, i])
            print(f"    {name:>35s}: {mean:.4f} ± {std:.4f}  (true: {theta_true[i]:.4f})")

    compare_posteriors(
        results["baseline"]["posterior_samples"],
        results["flow_decomposition"]["posterior_samples"],
        theta_true,
    )


def run_demo_abc(n_simulations: int = 50_000):
    """
    Demo mode using ABC rejection sampling (no sbi dependency).
    Same logical structure but uses ABC instead of SNPE.
    """
    print("=" * 72)
    print("DEMO MODE: surrogate simulator + ABC rejection")
    print("  (sbi not available — using ABC as a fallback)")
    print("=" * 72)

    theta_true = np.array([0.012, 0.6, 0.82])
    true_result = simulate_surrogate(theta_true, seed=999)
    print(f"\nTrue parameters: {dict(zip(PARAM_NAMES, theta_true))}")

    results = {}

    for observer_name, observer_fn, obs_names in [
        ("baseline", surrogate_baseline, BASELINE_NAMES),
        ("flow_decomposition", surrogate_flow, FLOW_NAMES),
    ]:
        print(f"\n{'─' * 72}")
        print(f"Pipeline: {observer_name}_observer ({len(obs_names)} observables)")
        print(f"{'─' * 72}")

        observed = observer_fn(true_result)

        # Step 1: Sample from prior and simulate (mirrors sampler.parallel_run)
        print(f"  Step 1/3: Sampling θ from prior and running {n_simulations} simulations...")
        thetas = prior_sampler(n_simulations)
        distances = np.zeros(n_simulations)

        for i in range(n_simulations):
            sim_result = simulate_surrogate(thetas[i], seed=i)
            simulated = observer_fn(sim_result)
            diff = (simulated - observed) / np.where(
                np.abs(observed) > 1e-10, np.abs(observed), 1.0
            )
            distances[i] = np.sqrt(np.mean(diff ** 2))

        # Step 2: Accept closest matches (ABC rejection)
        n_accept = max(int(n_simulations * 0.01), 100)
        threshold = np.sort(distances)[n_accept]
        accepted = thetas[distances <= threshold]
        print(f"  Step 2/3: Accepted {len(accepted)}/{n_simulations} (ε = {threshold:.4f})")

        results[observer_name] = {
            "posterior_samples": accepted,
            "theta_true": theta_true,
        }

        # Step 3: Posterior summary
        print(f"  Step 3/3: Posterior summary ({observer_name}):")
        for i, name in enumerate(PARAM_NAMES):
            mean = np.mean(accepted[:, i])
            std = np.std(accepted[:, i])
            print(f"    {name:>35s}: {mean:.4f} ± {std:.4f}  (true: {theta_true[i]:.4f})")

    compare_posteriors(
        results["baseline"]["posterior_samples"],
        results["flow_decomposition"]["posterior_samples"],
        theta_true,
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

    # Generate figure
    plot_comparison(posterior_baseline, posterior_flow, theta_true)


def plot_comparison(
    posterior_baseline: np.ndarray,
    posterior_flow: np.ndarray,
    theta_true: np.ndarray,
):
    """Generate comparison figure."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle(
        "Posterior Comparison: baseline_observer vs flow_decomposition_observer",
        fontsize=13, fontweight="bold", y=0.98,
    )

    color_baseline = "#D6604D"
    color_flow = "#2166AC"

    # Row 1: Marginal posteriors
    for i, (name, ax) in enumerate(zip(PARAM_NAMES, axes[0])):
        bins = np.linspace(PRIOR_BOUNDS[i, 0], PRIOR_BOUNDS[i, 1], 40)

        ax.hist(posterior_baseline[:, i], bins=bins, density=True,
                alpha=0.5, color=color_baseline, label="Baseline",
                edgecolor="white", linewidth=0.5)
        ax.hist(posterior_flow[:, i], bins=bins, density=True,
                alpha=0.5, color=color_flow, label="Flow Decomp.",
                edgecolor="white", linewidth=0.5)
        ax.axvline(theta_true[i], color="black", linestyle="--",
                   linewidth=2, label="True θ*")
        ax.set_xlabel(name, fontsize=10)
        ax.set_ylabel("Posterior Density", fontsize=10)
        ax.set_title(f"(a.{i+1}) {name}", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)

    # Row 2: Pairwise scatter plots
    pairs = [(0, 1), (0, 2), (1, 2)]
    for idx, (i, j) in enumerate(pairs):
        ax = axes[1, idx]
        ax.scatter(posterior_baseline[:, i], posterior_baseline[:, j],
                   alpha=0.3, s=8, color=color_baseline, label="Baseline")
        ax.scatter(posterior_flow[:, i], posterior_flow[:, j],
                   alpha=0.3, s=8, color=color_flow, label="Flow Decomp.")
        ax.scatter([theta_true[i]], [theta_true[j]], marker="*", s=300,
                   color="black", zorder=10, label="True θ*",
                   edgecolors="white", linewidths=0.5)
        ax.set_xlabel(PARAM_NAMES[i], fontsize=10)
        ax.set_ylabel(PARAM_NAMES[j], fontsize=10)
        ax.set_title(
            f"(b.{idx+1}) {PARAM_NAMES[i][:12]} vs {PARAM_NAMES[j][:12]}",
            fontsize=11, fontweight="bold",
        )
        ax.legend(fontsize=8, markerscale=2)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_dir = Path(__file__).parent
    plt.savefig(out_dir / "observer_comparison_figure.png",
                dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(out_dir / "observer_comparison_figure.pdf",
                bbox_inches="tight", facecolor="white")
    plt.close()
    print("Figure saved to: examples/observer_comparison_figure.png")
    print("Figure saved to: examples/observer_comparison_figure.pdf")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Compare baseline vs flow_decomposition observer for SBI."
    )
    parser.add_argument(
        "--pickle_path", type=str, default=None,
        help="Path to DataWrapper pickle for full macromodel run.",
    )
    parser.add_argument(
        "--n_simulations", type=int, default=1_000,
        help="Number of simulations for demo mode (default: 10000).",
    )
    parser.add_argument(
        "--n_runs_per_core", type=int, default=50,
        help="Simulations per core for full macromodel mode (default: 50).",
    )
    args = parser.parse_args()

    if args.pickle_path is not None:
        # Full macromodel mode
        if not MACROCALIB_AVAILABLE:
            print("ERROR: macrocalib package not available. "
                  "Run from the project root with the correct environment.")
            sys.exit(1)
        if not SBI_AVAILABLE:
            print("ERROR: sbi/torch not available. "
                  "Install with: pip install sbi")
            sys.exit(1)
        run_full_pipeline(args.pickle_path, args.n_runs_per_core)
    else:
        # Demo mode
        print("No --pickle_path provided. Running in demo mode.\n")
        if SBI_AVAILABLE:
            run_demo_with_sbi(n_simulations=args.n_simulations)
        else:
            print("(sbi not available — falling back to ABC rejection)\n")
            run_demo_abc(n_simulations=min(args.n_simulations * 5, 50_000))


if __name__ == "__main__":
    main()
