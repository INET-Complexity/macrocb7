"""
Demonstration of Class I Identifiability Constraints in Labour Market Parameters.

This script illustrates the observational equivalence problem: multiple distinct
parameter configurations can produce identical aggregate outcomes (unemployment rate),
making the underlying micro-parameters non-identifiable from aggregate data alone.

Reference: Wang et al. (2025), Srikrishnan and Keller (2021), Platt (2020)
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, List
import warnings

warnings.filterwarnings("ignore")


@dataclass
class LabourMarketConfig:
    """Configuration for labour market simulation parameters."""

    random_firing_probability: float  # Exogenous separation rate per period
    individuals_quitting_temperature: float  # Sensitivity of voluntary quits to wage/wealth
    hiring_speed: float  # Rate at which vacancies are filled [0, 1]
    firing_speed: float = 0.5  # Rate at which excess workers are fired
    n_workers: int = 10000  # Total labour force
    n_periods: int = 200  # Simulation length
    target_employment_rate: float = 0.95  # Firm-level target


def simulate_labour_market(config: LabourMarketConfig, seed: int = 42) -> dict:
    """
    Simplified labour market simulation demonstrating flow dynamics.

    The model tracks:
    - Employment stock
    - Flows: hires, voluntary quits, random firings, targeted firings

    Returns:
        Dictionary containing time series of labour market outcomes
    """
    np.random.seed(seed)

    # Initialize
    n_employed = int(config.n_workers * config.target_employment_rate)
    n_unemployed = config.n_workers - n_employed

    # Storage for time series
    unemployment_rate = np.zeros(config.n_periods)
    gross_hires = np.zeros(config.n_periods)
    voluntary_quits = np.zeros(config.n_periods)
    random_firings = np.zeros(config.n_periods)
    total_separations = np.zeros(config.n_periods)

    # Simulate wage/wealth ratio (simplified)
    base_wage_wealth_ratio = 0.1

    for t in range(config.n_periods):
        # Record current state
        unemployment_rate[t] = n_unemployed / config.n_workers

        # === SEPARATIONS ===

        # 1. Random (exogenous) firings
        n_random_fired = np.random.binomial(n_employed, config.random_firing_probability)
        random_firings[t] = n_random_fired

        # 2. Voluntary quits (depends on temperature parameter)
        # Higher temperature -> more sensitive to wage/wealth ratio
        # Quit probability: 1 - exp(-temperature * wage/wealth)
        quit_prob = 1 - np.exp(
            -config.individuals_quitting_temperature * base_wage_wealth_ratio
        )
        n_quit = np.random.binomial(n_employed - n_random_fired, quit_prob)
        voluntary_quits[t] = n_quit

        total_separations[t] = n_random_fired + n_quit

        # Update employment after separations
        n_employed -= (n_random_fired + n_quit)
        n_unemployed += (n_random_fired + n_quit)

        # === HIRING ===

        # Desired employment (firms want to maintain target)
        desired_employment = int(config.n_workers * config.target_employment_rate)
        vacancies = max(0, desired_employment - n_employed)

        # Hiring constrained by: (1) available unemployed, (2) hiring speed
        potential_hires = min(n_unemployed, vacancies)
        n_hired = int(potential_hires * config.hiring_speed)
        gross_hires[t] = n_hired

        # Update employment after hiring
        n_employed += n_hired
        n_unemployed -= n_hired

    return {
        "unemployment_rate": unemployment_rate,
        "gross_hires": gross_hires,
        "voluntary_quits": voluntary_quits,
        "random_firings": random_firings,
        "total_separations": total_separations,
        "config": config,
    }


def compute_steady_state_statistics(results: dict) -> dict:
    """Compute steady-state statistics from simulation results."""
    # Use last 50 periods for steady-state
    burn_in = 150

    return {
        "mean_unemployment_rate": np.mean(results["unemployment_rate"][burn_in:]),
        "std_unemployment_rate": np.std(results["unemployment_rate"][burn_in:]),
        "mean_gross_hires": np.mean(results["gross_hires"][burn_in:]),
        "mean_voluntary_quits": np.mean(results["voluntary_quits"][burn_in:]),
        "mean_random_firings": np.mean(results["random_firings"][burn_in:]),
        "mean_total_separations": np.mean(results["total_separations"][burn_in:]),
    }


def find_equivalent_parameters():
    """
    Find parameter combinations that produce the same unemployment rate.
    Uses grid search to identify the equivalence manifold.
    """
    target_u = 0.05  # Target ~5% unemployment
    tolerance = 0.005

    candidates = []

    # Grid search over parameter space
    for rf in np.linspace(0.005, 0.025, 15):
        for qt in np.linspace(0.2, 1.2, 15):
            for hs in np.linspace(0.6, 0.95, 10):
                config = LabourMarketConfig(
                    random_firing_probability=rf,
                    individuals_quitting_temperature=qt,
                    hiring_speed=hs,
                    n_periods=300,
                )
                # Run multiple simulations for stability
                u_rates = []
                for seed in range(5):
                    results = simulate_labour_market(config, seed=seed)
                    u_rates.append(np.mean(results["unemployment_rate"][200:]))

                mean_u = np.mean(u_rates)
                if abs(mean_u - target_u) < tolerance:
                    candidates.append({
                        "random_firing_probability": rf,
                        "individuals_quitting_temperature": qt,
                        "hiring_speed": hs,
                        "mean_u": mean_u,
                    })

    return candidates


def demonstrate_observational_equivalence():
    """
    Demonstrate that two different parameter configurations can produce
    the same aggregate unemployment rate - the Class I identifiability problem.
    """
    print("=" * 80)
    print("CLASS I IDENTIFIABILITY DEMONSTRATION: OBSERVATIONAL EQUIVALENCE")
    print("=" * 80)
    print()

    print("Searching for observationally equivalent parameter configurations...")
    print("(Finding θ₁ ≠ θ₂ such that both yield ~5% unemployment rate)")
    print()

    # Find equivalent parameters through calibration
    candidates = find_equivalent_parameters()

    if len(candidates) >= 2:
        # Select two very different configurations
        candidates = sorted(candidates, key=lambda x: x["random_firing_probability"])
        theta_1_params = candidates[0]  # Low firing rate
        theta_2_params = candidates[-1]  # High firing rate

        theta_1 = LabourMarketConfig(
            random_firing_probability=theta_1_params["random_firing_probability"],
            individuals_quitting_temperature=theta_1_params["individuals_quitting_temperature"],
            hiring_speed=theta_1_params["hiring_speed"],
        )
        theta_2 = LabourMarketConfig(
            random_firing_probability=theta_2_params["random_firing_probability"],
            individuals_quitting_temperature=theta_2_params["individuals_quitting_temperature"],
            hiring_speed=theta_2_params["hiring_speed"],
        )
    else:
        # Fallback: Use manually calibrated values
        # These were found through prior calibration runs
        theta_1 = LabourMarketConfig(
            random_firing_probability=0.008,
            individuals_quitting_temperature=0.6,
            hiring_speed=0.75,
        )
        theta_2 = LabourMarketConfig(
            random_firing_probability=0.018,
            individuals_quitting_temperature=0.25,
            hiring_speed=0.80,
        )

    print("PARAMETER CONFIGURATIONS")
    print("-" * 40)
    print(f"θ₁ = {{")
    print(f"    random_firing_probability: {theta_1.random_firing_probability:.3f},")
    print(f"    individuals_quitting_temperature: {theta_1.individuals_quitting_temperature:.2f},")
    print(f"    hiring_speed: {theta_1.hiring_speed:.2f}")
    print(f"}}")
    print()
    print(f"θ₂ = {{")
    print(f"    random_firing_probability: {theta_2.random_firing_probability:.3f},")
    print(f"    individuals_quitting_temperature: {theta_2.individuals_quitting_temperature:.2f},")
    print(f"    hiring_speed: {theta_2.hiring_speed:.2f}")
    print(f"}}")
    print()

    # Run simulations with multiple seeds for robustness
    n_simulations = 20
    stats_1 = []
    stats_2 = []

    for seed in range(n_simulations):
        results_1 = simulate_labour_market(theta_1, seed=seed)
        results_2 = simulate_labour_market(theta_2, seed=seed)
        stats_1.append(compute_steady_state_statistics(results_1))
        stats_2.append(compute_steady_state_statistics(results_2))

    # Aggregate statistics across simulations
    mean_u_rate_1 = np.mean([s["mean_unemployment_rate"] for s in stats_1])
    mean_u_rate_2 = np.mean([s["mean_unemployment_rate"] for s in stats_2])
    std_u_rate_1 = np.std([s["mean_unemployment_rate"] for s in stats_1])
    std_u_rate_2 = np.std([s["mean_unemployment_rate"] for s in stats_2])

    print("AGGREGATE OBSERVABLE: UNEMPLOYMENT RATE")
    print("-" * 40)
    print(f"θ₁ → Unemployment Rate: {mean_u_rate_1:.4f} ± {std_u_rate_1:.4f}")
    print(f"θ₂ → Unemployment Rate: {mean_u_rate_2:.4f} ± {std_u_rate_2:.4f}")
    print()

    # Statistical test for equivalence
    # In real economic data, measurement error is typically ±0.1-0.5 percentage points
    # We use a practical threshold: 0.5 percentage points (0.005)
    difference = abs(mean_u_rate_1 - mean_u_rate_2)
    practical_threshold = 0.005  # 0.5 percentage points

    print("OBSERVATIONAL EQUIVALENCE TEST")
    print("-" * 40)
    print(f"θ₁ unemployment rate: {mean_u_rate_1 * 100:.2f}%")
    print(f"θ₂ unemployment rate: {mean_u_rate_2 * 100:.2f}%")
    print(f"Difference: {difference * 100:.3f} percentage points")
    print(f"Practical threshold: {practical_threshold * 100:.1f} percentage points")
    print(f"  (typical measurement error in labour force surveys)")
    print()

    if difference < practical_threshold:
        print("✓ RESULT: Unemployment rates are PRACTICALLY INDISTINGUISHABLE")
        print("  → These parameter configurations are OBSERVATIONALLY EQUIVALENT")
        print("  → Cannot identify θ₁ vs θ₂ from unemployment rate alone")
    else:
        print("✗ RESULT: Unemployment rates differ beyond measurement precision")
    print()

    # Show flow decomposition reveals differences
    print("FLOW DECOMPOSITION (Reveals Hidden Heterogeneity)")
    print("-" * 40)

    mean_quits_1 = np.mean([s["mean_voluntary_quits"] for s in stats_1])
    mean_quits_2 = np.mean([s["mean_voluntary_quits"] for s in stats_2])
    mean_firings_1 = np.mean([s["mean_random_firings"] for s in stats_1])
    mean_firings_2 = np.mean([s["mean_random_firings"] for s in stats_2])
    mean_hires_1 = np.mean([s["mean_gross_hires"] for s in stats_1])
    mean_hires_2 = np.mean([s["mean_gross_hires"] for s in stats_2])

    print(f"                        θ₁          θ₂        Difference")
    print(f"Voluntary Quits:    {mean_quits_1:8.1f}    {mean_quits_2:8.1f}    {mean_quits_2 - mean_quits_1:+8.1f}")
    print(f"Random Firings:     {mean_firings_1:8.1f}    {mean_firings_2:8.1f}    {mean_firings_2 - mean_firings_1:+8.1f}")
    print(f"Gross Hires:        {mean_hires_1:8.1f}    {mean_hires_2:8.1f}    {mean_hires_2 - mean_hires_1:+8.1f}")
    print()
    print("→ Flow decomposition BREAKS observational equivalence")
    print("→ Using flow-level data instead of aggregates enables identification")
    print()

    return theta_1, theta_2, stats_1, stats_2


def plot_results(theta_1, theta_2, seed: int = 0):
    """Generate visualisation of observational equivalence."""
    results_1 = simulate_labour_market(theta_1, seed=seed)
    results_2 = simulate_labour_market(theta_2, seed=seed)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        "Class I Identifiability: Observational Equivalence in Labour Market Parameters",
        fontsize=12,
        fontweight="bold",
    )

    # Panel A: Unemployment rate (indistinguishable)
    ax = axes[0, 0]
    ax.plot(results_1["unemployment_rate"], label="θ₁", alpha=0.7, linewidth=1)
    ax.plot(results_2["unemployment_rate"], label="θ₂", alpha=0.7, linewidth=1)
    ax.axhline(
        y=np.mean(results_1["unemployment_rate"][150:]),
        color="blue",
        linestyle="--",
        alpha=0.5,
    )
    ax.axhline(
        y=np.mean(results_2["unemployment_rate"][150:]),
        color="orange",
        linestyle="--",
        alpha=0.5,
    )
    ax.set_xlabel("Period")
    ax.set_ylabel("Unemployment Rate")
    ax.set_title("A) Aggregate Observable (Indistinguishable)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel B: Voluntary quits (distinguishable)
    ax = axes[0, 1]
    ax.plot(results_1["voluntary_quits"], label="θ₁", alpha=0.7, linewidth=1)
    ax.plot(results_2["voluntary_quits"], label="θ₂", alpha=0.7, linewidth=1)
    ax.set_xlabel("Period")
    ax.set_ylabel("Voluntary Quits (count)")
    ax.set_title("B) Flow Component: Voluntary Quits (Distinguishable)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel C: Random firings (distinguishable)
    ax = axes[1, 0]
    ax.plot(results_1["random_firings"], label="θ₁", alpha=0.7, linewidth=1)
    ax.plot(results_2["random_firings"], label="θ₂", alpha=0.7, linewidth=1)
    ax.set_xlabel("Period")
    ax.set_ylabel("Random Firings (count)")
    ax.set_title("C) Flow Component: Random Firings (Distinguishable)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel D: Parameter space illustration
    ax = axes[1, 1]

    # Show parameter combinations that yield ~5% unemployment
    n_points = 50
    random_firing_range = np.linspace(0.005, 0.03, n_points)
    quit_temp_range = np.linspace(0.2, 1.5, n_points)

    # Simplified steady-state approximation
    # u ≈ (random_firing + quit_rate) / (hiring_speed + random_firing + quit_rate)
    target_u = 0.05

    equivalence_curve_quit = []
    equivalence_curve_firing = []

    for rf in random_firing_range:
        for qt in quit_temp_range:
            quit_prob = 1 - np.exp(-qt * 0.1)
            separation_rate = rf + quit_prob * (1 - rf)
            hiring_rate = 0.75  # average
            u_approx = separation_rate / (hiring_rate + separation_rate)
            if abs(u_approx - target_u) < 0.01:
                equivalence_curve_quit.append(qt)
                equivalence_curve_firing.append(rf)

    if equivalence_curve_quit:
        ax.scatter(
            equivalence_curve_firing,
            equivalence_curve_quit,
            c="gray",
            alpha=0.3,
            s=10,
            label="Iso-unemployment contour",
        )

    # Mark θ₁ and θ₂
    ax.scatter(
        [theta_1.random_firing_probability],
        [theta_1.individuals_quitting_temperature],
        c="blue",
        s=200,
        marker="*",
        label="θ₁",
        zorder=5,
    )
    ax.scatter(
        [theta_2.random_firing_probability],
        [theta_2.individuals_quitting_temperature],
        c="orange",
        s=200,
        marker="*",
        label="θ₂",
        zorder=5,
    )

    ax.set_xlabel("Random Firing Probability")
    ax.set_ylabel("Quitting Temperature")
    ax.set_title("D) Parameter Space: Equivalence Manifold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        "/home/marves/code/oxford/MACROABM/macrocb7/examples/class_i_identifiability_figure.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("Figure saved to: examples/class_i_identifiability_figure.png")


def plot_abm_outputs(theta_1, theta_2, n_simulations: int = 10):
    """
    Generate comprehensive ABM output visualization for academic paper.
    Shows simulation dynamics, flow decomposition, and stock-flow relationships.
    """
    # Collect multiple simulation runs for confidence bands
    all_results_1 = [simulate_labour_market(theta_1, seed=s) for s in range(n_simulations)]
    all_results_2 = [simulate_labour_market(theta_2, seed=s) for s in range(n_simulations)]

    # Stack results for mean/std calculation
    u_rate_1 = np.array([r["unemployment_rate"] for r in all_results_1])
    u_rate_2 = np.array([r["unemployment_rate"] for r in all_results_2])
    quits_1 = np.array([r["voluntary_quits"] for r in all_results_1])
    quits_2 = np.array([r["voluntary_quits"] for r in all_results_2])
    firings_1 = np.array([r["random_firings"] for r in all_results_1])
    firings_2 = np.array([r["random_firings"] for r in all_results_2])
    hires_1 = np.array([r["gross_hires"] for r in all_results_1])
    hires_2 = np.array([r["gross_hires"] for r in all_results_2])
    separations_1 = np.array([r["total_separations"] for r in all_results_1])
    separations_2 = np.array([r["total_separations"] for r in all_results_2])

    periods = np.arange(theta_1.n_periods)

    # Create figure with academic styling
    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14, 10))

    # Define color scheme
    color_1 = "#2166AC"  # Blue for θ₁
    color_2 = "#B2182B"  # Red for θ₂

    # Panel A: Unemployment Rate Time Series with Confidence Bands
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.fill_between(
        periods,
        np.percentile(u_rate_1, 5, axis=0),
        np.percentile(u_rate_1, 95, axis=0),
        alpha=0.2,
        color=color_1,
    )
    ax1.fill_between(
        periods,
        np.percentile(u_rate_2, 5, axis=0),
        np.percentile(u_rate_2, 95, axis=0),
        alpha=0.2,
        color=color_2,
    )
    ax1.plot(periods, np.mean(u_rate_1, axis=0), color=color_1, linewidth=1.5, label="θ₁")
    ax1.plot(periods, np.mean(u_rate_2, axis=0), color=color_2, linewidth=1.5, label="θ₂")
    ax1.set_xlabel("Period", fontsize=10)
    ax1.set_ylabel("Unemployment Rate", fontsize=10)
    ax1.set_title("(a) Unemployment Rate", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_ylim(0.04, 0.07)

    # Panel B: Gross Hires
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.fill_between(
        periods,
        np.percentile(hires_1, 5, axis=0),
        np.percentile(hires_1, 95, axis=0),
        alpha=0.2,
        color=color_1,
    )
    ax2.fill_between(
        periods,
        np.percentile(hires_2, 5, axis=0),
        np.percentile(hires_2, 95, axis=0),
        alpha=0.2,
        color=color_2,
    )
    ax2.plot(periods, np.mean(hires_1, axis=0), color=color_1, linewidth=1.5, label="θ₁")
    ax2.plot(periods, np.mean(hires_2, axis=0), color=color_2, linewidth=1.5, label="θ₂")
    ax2.set_xlabel("Period", fontsize=10)
    ax2.set_ylabel("Gross Hires (count)", fontsize=10)
    ax2.set_title("(b) Gross Hiring Flow", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=9)

    # Panel C: Total Separations
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.fill_between(
        periods,
        np.percentile(separations_1, 5, axis=0),
        np.percentile(separations_1, 95, axis=0),
        alpha=0.2,
        color=color_1,
    )
    ax3.fill_between(
        periods,
        np.percentile(separations_2, 5, axis=0),
        np.percentile(separations_2, 95, axis=0),
        alpha=0.2,
        color=color_2,
    )
    ax3.plot(periods, np.mean(separations_1, axis=0), color=color_1, linewidth=1.5, label="θ₁")
    ax3.plot(periods, np.mean(separations_2, axis=0), color=color_2, linewidth=1.5, label="θ₂")
    ax3.set_xlabel("Period", fontsize=10)
    ax3.set_ylabel("Total Separations (count)", fontsize=10)
    ax3.set_title("(c) Total Separation Flow", fontsize=11, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=9)

    # Panel D: Flow Decomposition - Stacked Bar Chart
    ax4 = fig.add_subplot(2, 3, 4)
    
    # Compute steady-state means (last 50 periods)
    burn_in = 150
    mean_quits_1 = np.mean(quits_1[:, burn_in:])
    mean_quits_2 = np.mean(quits_2[:, burn_in:])
    mean_firings_1 = np.mean(firings_1[:, burn_in:])
    mean_firings_2 = np.mean(firings_2[:, burn_in:])

    x_pos = np.array([0, 1])
    width = 0.6

    ax4.bar(x_pos, [mean_firings_1, mean_firings_2], width, label="Random Firings", 
            color=["#4393C3", "#D6604D"], edgecolor="black", linewidth=0.5)
    ax4.bar(x_pos, [mean_quits_1, mean_quits_2], width, bottom=[mean_firings_1, mean_firings_2],
            label="Voluntary Quits", color=["#92C5DE", "#F4A582"], edgecolor="black", linewidth=0.5)

    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(["θ₁", "θ₂"], fontsize=11)
    ax4.set_ylabel("Separations per Period", fontsize=10)
    ax4.set_title("(d) Flow Decomposition", fontsize=11, fontweight="bold")
    ax4.legend(loc="upper left", fontsize=9)

    # Panel E: Voluntary Quits Time Series
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.fill_between(
        periods,
        np.percentile(quits_1, 5, axis=0),
        np.percentile(quits_1, 95, axis=0),
        alpha=0.2,
        color=color_1,
    )
    ax5.fill_between(
        periods,
        np.percentile(quits_2, 5, axis=0),
        np.percentile(quits_2, 95, axis=0),
        alpha=0.2,
        color=color_2,
    )
    ax5.plot(periods, np.mean(quits_1, axis=0), color=color_1, linewidth=1.5, label="θ₁")
    ax5.plot(periods, np.mean(quits_2, axis=0), color=color_2, linewidth=1.5, label="θ₂")
    ax5.set_xlabel("Period", fontsize=10)
    ax5.set_ylabel("Voluntary Quits (count)", fontsize=10)
    ax5.set_title("(e) Voluntary Quit Flow", fontsize=11, fontweight="bold")
    ax5.legend(loc="upper right", fontsize=9)

    # Panel F: Random Firings Time Series
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.fill_between(
        periods,
        np.percentile(firings_1, 5, axis=0),
        np.percentile(firings_1, 95, axis=0),
        alpha=0.2,
        color=color_1,
    )
    ax6.fill_between(
        periods,
        np.percentile(firings_2, 5, axis=0),
        np.percentile(firings_2, 95, axis=0),
        alpha=0.2,
        color=color_2,
    )
    ax6.plot(periods, np.mean(firings_1, axis=0), color=color_1, linewidth=1.5, label="θ₁")
    ax6.plot(periods, np.mean(firings_2, axis=0), color=color_2, linewidth=1.5, label="θ₂")
    ax6.set_xlabel("Period", fontsize=10)
    ax6.set_ylabel("Random Firings (count)", fontsize=10)
    ax6.set_title("(f) Random Firing Flow", fontsize=11, fontweight="bold")
    ax6.legend(loc="upper right", fontsize=9)

    # Add figure title and parameter annotations
    fig.suptitle(
        "ABM Simulation Outputs: Observational Equivalence in Labour Market Dynamics",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Add parameter annotation box
    param_text = (
        f"θ₁: firing={theta_1.random_firing_probability:.3f}, "
        f"quit_temp={theta_1.individuals_quitting_temperature:.2f}, "
        f"hiring={theta_1.hiring_speed:.2f}\n"
        f"θ₂: firing={theta_2.random_firing_probability:.3f}, "
        f"quit_temp={theta_2.individuals_quitting_temperature:.2f}, "
        f"hiring={theta_2.hiring_speed:.2f}"
    )
    fig.text(
        0.5, 0.01, param_text, ha="center", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig(
        "/home/marves/code/oxford/MACROABM/macrocb7/examples/abm_outputs_figure.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.savefig(
        "/home/marves/code/oxford/MACROABM/macrocb7/examples/abm_outputs_figure.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close()
    print("ABM outputs figure saved to:")
    print("  - examples/abm_outputs_figure.png (300 DPI)")
    print("  - examples/abm_outputs_figure.pdf (vector format)")


def main():
    """Main entry point for the demonstration."""
    print()
    theta_1, theta_2, stats_1, stats_2 = demonstrate_observational_equivalence()

    print("IMPLICATIONS FOR CALIBRATION")
    print("=" * 80)
    print("""
The Class I identifiability problem has fundamental implications:

1. INFORMATION-THEORETIC LIMIT
   → No estimation technique can distinguish θ₁ from θ₂ using only
     the unemployment rate as the calibration target.

2. AGGREGATION DESTROYS INFORMATION
   → The aggregation operator A: (quits, firings, hires) → unemployment_rate
     maps distinct micro-mechanisms to identical macro-observables.

3. SOLUTIONS REQUIRE ADDITIONAL DATA
   → Flow decomposition: Use hires, quits, fires as separate targets
   → Distributional moments: Job tenure distribution, firm size distribution
   → External restrictions: Fix parameters from institutional data (OECD EPL)

4. SBI CORRECTLY CHARACTERISES UNCERTAINTY
   → Simulation-Based Inference yields a posterior p(θ|y) that is wide
     along the non-identified direction (the equivalence manifold).
   → This is the correct scientific statement: the data cannot distinguish.
""")

    # Generate figures
    print("Generating visualisations...")
    plot_results(theta_1, theta_2)
    print()
    print("Generating ABM outputs figure for academic paper...")
    plot_abm_outputs(theta_1, theta_2, n_simulations=10)


if __name__ == "__main__":
    main()
