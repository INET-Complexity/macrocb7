"""
State-of-the-Art Techniques for Mitigating Class I Identifiability Constraints
in ABM Labour Market Calibration.

This module demonstrates five techniques that can be applied to the existing
macrocalib pipeline to improve parameter identifiability in the labour market
module of the ABM.

Techniques:
    1. Enriched Observer Function (Flow Decomposition)
    2. Posterior Sensitivity and Identifiability Diagnostics
    3. Informative Priors from Institutional Data
    4. Learned Sufficient Summary Statistics
    5. Sequential Estimation with Targeted Rounds (Multi-Round SNPE)

Each technique is presented with code that integrates directly with the
existing `macrocalib` Sampler and SNPE training pipeline.

References:
    - Dyer et al. (2024): Identifiability in ABMs
    - Cranmer et al. (2020): Frontier of SBI
    - Monti et al. (2022): Learning ABMs from data
    - Fair & Guerrero (2025): Endogenous labour flow networks
    - Lueckmann et al. (2021): Benchmarking SBI
"""

import numpy as np
from typing import Callable, Optional

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except (ImportError, AttributeError):
    TORCH_AVAILABLE = False


# =============================================================================
# TECHNIQUE 1: ENRICHED OBSERVER FUNCTION (FLOW DECOMPOSITION)
# =============================================================================
#
# Current state: The existing observer function extracts aggregate-level
# statistics (e.g., unemployment_rate from economy_ts). This loses the
# flow-level information that distinguishes different parameter regimes.
#
# Improvement: Expand the observer to include labour market flow data
# that the model already tracks but does not use for calibration.
#
# Reference: Fair & Guerrero (2025), WorkSim (Goudet et al., 2017)
# =============================================================================

def enriched_labour_market_observer(simulation) -> np.ndarray:
    """
    Observer function that extracts both aggregate stocks AND labour
    market flow decomposition data from a completed simulation.

    This directly addresses Class I identifiability by breaking the
    aggregation operator A into its constituent components, such that
    different parameter configurations that produce the same unemployment
    rate will produce distinguishable flow patterns.

    Integrates with:
        macrocalib.sampler.Sampler(observer=enriched_labour_market_observer)

    Parameters
    ----------
    simulation : macromodel.simulation.Simulation
        A simulation that has been run to completion.

    Returns
    -------
    np.ndarray
        Vector of observables including both stocks and flows.
    """
    # Access the economy-level time series
    # (Available in the codebase: macromodel/economy/economy_ts.py)
    economy_ts = simulation.economies[0].ts

    # Access the labour market time series
    # (Available in the codebase: macromodel/markets/labour_market/labour_market_ts.py)
    labour_market_ts = simulation.economies[0].labour_market.ts

    # Access individual-level time series
    # (Available in the codebase: macromodel/agents/individuals/individuals_ts.py)
    individuals_ts = simulation.economies[0].individuals.ts

    # --- AGGREGATE STOCKS (current approach) ---
    unemployment_rate = economy_ts.current("unemployment_rate")
    participation_rate = economy_ts.current("participation_rate")
    vacancy_rate = economy_ts.current("vacancy_rate")

    # --- LABOUR MARKET FLOWS (new: breaks observational equivalence) ---
    # These are already tracked in labour_market_ts but not used as
    # calibration targets. Including them is the single most impactful
    # improvement for Class I identifiability.
    gross_hires = labour_market_ts.current("num_individuals_newly_joining")
    random_firings = labour_market_ts.current("num_individuals_newly_randomly_fired")
    voluntary_quits = labour_market_ts.current("num_individuals_newly_randomly_quit")
    targeted_firings = labour_market_ts.current("num_individuals_newly_fired")
    total_separations = labour_market_ts.current("num_individuals_newly_leaving")

    # --- FLOW RATIOS (derived: informative about micro-mechanisms) ---
    n_employed = labour_market_ts.current("num_employed_individuals_before_clearing")
    quit_rate = voluntary_quits / max(n_employed, 1)
    firing_rate = random_firings / max(n_employed, 1)
    hiring_rate = gross_hires / max(n_employed, 1)
    job_reallocation = economy_ts.current("job_reallocation_rate")

    # --- TIME SERIES MOMENTS (temporal structure aids identification) ---
    unemployment_series = np.array(economy_ts.all("unemployment_rate")).flatten()
    u_mean = np.mean(unemployment_series)
    u_std = np.std(unemployment_series)
    u_autocorr = np.corrcoef(unemployment_series[:-1], unemployment_series[1:])[0, 1] \
        if len(unemployment_series) > 2 else 0.0

    # --- WAGE STATISTICS (additional cross-section moments) ---
    total_wages = economy_ts.current("total_compensation_of_employees")

    # Combine all observables into a single vector
    observables = np.array([
        # Stocks (3)
        float(unemployment_rate),
        float(participation_rate),
        float(vacancy_rate),
        # Flow levels (4)
        float(gross_hires),
        float(random_firings),
        float(voluntary_quits),
        float(targeted_firings),
        # Flow rates (4)
        float(quit_rate),
        float(firing_rate),
        float(hiring_rate),
        float(job_reallocation),
        # Temporal moments (3)
        float(u_mean),
        float(u_std),
        float(u_autocorr),
        # Wages (1)
        float(total_wages),
    ])

    return observables


# Comparison: what the current (minimal) observer likely looks like
def baseline_observer(simulation) -> np.ndarray:
    """
    Minimal observer using only aggregate stocks.
    This is vulnerable to Class I identifiability problems.
    """
    economy_ts = simulation.economies[0].ts
    return np.array([
        float(economy_ts.current("unemployment_rate")),
        float(economy_ts.current("total_growth")),
        float(economy_ts.current("cpi_inflation")),
    ])


# =============================================================================
# TECHNIQUE 2: POSTERIOR SENSITIVITY AND IDENTIFIABILITY DIAGNOSTICS
# =============================================================================
#
# After running SBI, the posterior p(θ|y) encodes information about
# identifiability. If parameters are non-identifiable, the posterior
# will be diffuse along certain directions (the equivalence manifold).
#
# This technique provides diagnostic tools to detect and quantify
# Class I problems in the estimated posterior.
#
# Reference: Lueckmann et al. (2021), Dyer et al. (2024)
# =============================================================================

class IdentifiabilityDiagnostics:
    """
    Diagnostic tools for detecting Class I identifiability problems
    in SBI posteriors.

    These diagnostics should be run after training to assess whether
    the enriched observer function has resolved the identifiability
    problem or whether further mitigations are needed.

    Usage:
        posterior = training_pipeline(x, theta)
        diag = IdentifiabilityDiagnostics(posterior, prior)
        report = diag.full_report(observed_data)
    """

    def __init__(self, posterior, prior_bounds: np.ndarray):
        """
        Parameters
        ----------
        posterior : sbi.inference.Posterior
            Trained posterior from the SNPE pipeline.
        prior_bounds : np.ndarray
            Shape (n_params, 2), lower and upper bounds of the prior.
        """
        self.posterior = posterior
        self.prior_bounds = prior_bounds
        self.n_params = prior_bounds.shape[0]

    def posterior_concentration(
        self,
        observed_data,
        n_samples: int = 10_000,
    ) -> dict:
        """
        Measure how much the posterior concentrates relative to the prior.

        A well-identified parameter will have posterior variance much smaller
        than the prior variance. A non-identified parameter will have
        posterior ≈ prior (no learning from data).

        Parameters
        ----------
        observed_data : torch.Tensor
            The real-world observables vector.
        n_samples : int
            Number of posterior samples.

        Returns
        -------
        dict
            Per-parameter concentration ratios and identifiability flags.
        """
        samples = self.posterior.sample((n_samples,), x=observed_data).numpy()

        prior_widths = self.prior_bounds[:, 1] - self.prior_bounds[:, 0]
        posterior_stds = np.std(samples, axis=0)

        # Concentration ratio: posterior_std / prior_width
        # Small values → well identified
        # Values near 1/sqrt(12) ≈ 0.29 → uniform-like → non-identified
        concentration_ratios = posterior_stds / prior_widths

        # Threshold: if posterior width > 50% of prior width, flag as poorly identified
        identifiable = concentration_ratios < 0.15

        return {
            "posterior_stds": posterior_stds,
            "prior_widths": prior_widths,
            "concentration_ratios": concentration_ratios,
            "identifiable": identifiable,
        }

    def pairwise_correlations(
        self,
        observed_data,
        n_samples: int = 10_000,
        param_names: Optional[list[str]] = None,
    ) -> np.ndarray:
        """
        Compute pairwise posterior correlations to detect compensation
        patterns indicative of the equivalence manifold.

        Strong negative correlation between parameters (e.g., between
        random_firing_probability and individuals_quitting_temperature)
        indicates that they trade off against each other — the signature
        of Class I non-identifiability.

        Parameters
        ----------
        observed_data : torch.Tensor
            The real-world observables vector.
        n_samples : int
            Number of posterior samples.
        param_names : list[str], optional
            Parameter names for reporting.

        Returns
        -------
        np.ndarray
            Correlation matrix of posterior samples.
        """
        samples = self.posterior.sample((n_samples,), x=observed_data).numpy()
        corr_matrix = np.corrcoef(samples.T)

        if param_names is not None:
            print("Posterior Correlation Matrix:")
            print("-" * 60)
            header = f"{'':>30}" + "".join(f"{p[:8]:>10}" for p in param_names)
            print(header)
            for i, name in enumerate(param_names):
                row = f"{name:>30}" + "".join(f"{corr_matrix[i, j]:>10.3f}" for j in range(len(param_names)))
                print(row)
            print()

            # Flag strong compensating pairs
            for i in range(len(param_names)):
                for j in range(i + 1, len(param_names)):
                    if abs(corr_matrix[i, j]) > 0.7:
                        direction = "compensating" if corr_matrix[i, j] < 0 else "reinforcing"
                        print(
                            f"  ⚠ {param_names[i]} ↔ {param_names[j]}: "
                            f"r = {corr_matrix[i, j]:.3f} ({direction})"
                        )

        return corr_matrix

    def simulation_based_calibration(
        self,
        simulator: Callable[[np.ndarray], np.ndarray],
        n_trials: int = 1000,
        n_posterior_samples: int = 500,
    ) -> np.ndarray:
        """
        Simulation-Based Calibration (SBC) to validate posterior coverage.

        For each trial: sample θ* from prior, simulate y* = M(θ*),
        compute posterior p(θ|y*), compute rank of θ* in posterior samples.
        Ranks should be uniformly distributed if posterior is well-calibrated.

        Non-uniform rank histograms indicate either:
        - Posterior is miscalibrated (SBI training issue)
        - Parameters are non-identifiable (Class I problem)

        Parameters
        ----------
        simulator : Callable
            Function mapping θ → y (from the Sampler).
        n_trials : int
            Number of SBC trials.
        n_posterior_samples : int
            Posterior samples per trial.

        Returns
        -------
        np.ndarray
            Rank matrix of shape (n_trials, n_params).

        Reference
        ---------
        Talts et al. (2018). "Validating Bayesian Inference Algorithms
        with Simulation-Based Calibration."
        """
        prior_samples = np.random.uniform(
            self.prior_bounds[:, 0],
            self.prior_bounds[:, 1],
            size=(n_trials, self.n_params),
        )

        ranks = np.zeros((n_trials, self.n_params))

        for i in range(n_trials):
            theta_star = prior_samples[i]
            y_star = simulator(theta_star)
            y_tensor = torch.tensor(y_star, dtype=torch.float32)

            posterior_samples = self.posterior.sample(
                (n_posterior_samples,), x=y_tensor
            ).numpy()

            # Compute rank of true parameter in posterior samples
            for p in range(self.n_params):
                ranks[i, p] = np.sum(posterior_samples[:, p] < theta_star[p])

        return ranks

    def full_report(
        self,
        observed_data,
        param_names: Optional[list[str]] = None,
    ) -> dict:
        """Generate comprehensive identifiability report."""
        print("=" * 60)
        print("CLASS I IDENTIFIABILITY DIAGNOSTIC REPORT")
        print("=" * 60)
        print()

        concentration = self.posterior_concentration(observed_data)
        corr_matrix = self.pairwise_correlations(
            observed_data, param_names=param_names
        )

        if param_names is not None:
            print("\nParameter Identifiability Assessment:")
            print("-" * 60)
            for i, name in enumerate(param_names):
                status = "✓ IDENTIFIED" if concentration["identifiable"][i] else "✗ NON-IDENTIFIED"
                print(
                    f"  {name:>35}: concentration = {concentration['concentration_ratios'][i]:.3f}  {status}"
                )

        return {
            "concentration": concentration,
            "correlations": corr_matrix,
        }


# =============================================================================
# TECHNIQUE 3: INFORMATIVE PRIORS FROM INSTITUTIONAL DATA
# =============================================================================
#
# Instead of using uniform/uninformative priors, constrain the prior
# distribution using external institutional data (e.g., OECD Employment
# Protection Legislation indices, national labour force survey data).
#
# This reduces the volume of the parameter space and can break
# degeneracies by anchoring parameters to external information.
#
# Reference: Srikrishnan & Keller (2021), Platt (2020)
# =============================================================================

def create_informative_prior(
    country: str = "GBR",
) -> Callable[[int], np.ndarray]:
    """
    Create an informative prior for labour market parameters based on
    institutional data from OECD/Eurostat.

    Instead of:
        random_firing_probability ~ Uniform(0, 0.05)
        quitting_temperature ~ Uniform(0, 2)
        hiring_speed ~ Uniform(0, 1)

    Use:
        random_firing_probability ~ Beta(α, β)  informed by separation rates
        quitting_temperature ~ LogNormal(μ, σ)   informed by quit/fire ratio
        hiring_speed ~ Beta(α, β)                informed by vacancy duration

    Parameters
    ----------
    country : str
        ISO 3-letter country code for OECD data lookup.

    Returns
    -------
    Callable[[int], np.ndarray]
        Prior sampler compatible with macrocalib.sampler.PriorSampler.
    """
    # External institutional data (example values for the UK)
    # These would be loaded from OECD/Eurostat datasets in production
    INSTITUTIONAL_DATA = {
        "GBR": {
            # Monthly separation rate from Labour Force Survey ≈ 1-3%
            "separation_rate_mean": 0.015,
            "separation_rate_std": 0.005,
            # Quit-to-firing ratio from JOLTS-equivalent ≈ 1.5-2.5
            "quit_fire_ratio_mean": 2.0,
            "quit_fire_ratio_std": 0.5,
            # Average vacancy duration ≈ 20-40 days → hiring speed ≈ 0.6-0.9
            "hiring_speed_mean": 0.75,
            "hiring_speed_std": 0.10,
            # Firing cost as fraction of annual wage (EPL index)
            "firing_cost_mean": 0.08,
            "firing_cost_std": 0.03,
        },
        "DEU": {
            "separation_rate_mean": 0.010,
            "separation_rate_std": 0.004,
            "quit_fire_ratio_mean": 1.5,
            "quit_fire_ratio_std": 0.4,
            "hiring_speed_mean": 0.65,
            "hiring_speed_std": 0.12,
            "firing_cost_mean": 0.15,
            "firing_cost_std": 0.05,
        },
    }

    data = INSTITUTIONAL_DATA.get(country, INSTITUTIONAL_DATA["GBR"])

    def prior_sampler(n: int) -> np.ndarray:
        """
        Sample n parameter vectors from the informative prior.

        Parameters
        ----------
        n : int
            Number of samples to generate.

        Returns
        -------
        np.ndarray
            Shape (n, 4) array of parameter vectors:
            [random_firing_prob, quitting_temperature, hiring_speed, firing_cost]
        """
        # Random firing probability: truncated normal
        random_firing = np.clip(
            np.random.normal(
                data["separation_rate_mean"],
                data["separation_rate_std"],
                size=n,
            ),
            0.001,
            0.05,
        )

        # Quitting temperature: log-normal (strictly positive)
        # Calibrated so that the implied quit/fire ratio matches data
        quitting_temp = np.clip(
            np.random.lognormal(
                mean=np.log(data["quit_fire_ratio_mean"]),
                sigma=0.3,
                size=n,
            ),
            0.1,
            5.0,
        )

        # Hiring speed: beta distribution centred on empirical mean
        alpha = data["hiring_speed_mean"] * 10
        beta = (1 - data["hiring_speed_mean"]) * 10
        hiring_speed = np.random.beta(alpha, beta, size=n)

        # Firing cost fraction: truncated normal
        firing_cost = np.clip(
            np.random.normal(
                data["firing_cost_mean"],
                data["firing_cost_std"],
                size=n,
            ),
            0.0,
            0.5,
        )

        return np.column_stack([
            random_firing,
            quitting_temp,
            hiring_speed,
            firing_cost,
        ])

    return prior_sampler


# =============================================================================
# TECHNIQUE 4: LEARNED SUFFICIENT SUMMARY STATISTICS
# =============================================================================
#
# Instead of manually selecting summary statistics (as in Technique 1),
# train a neural network to learn a low-dimensional embedding of the
# high-dimensional simulation output that is maximally informative
# about the parameters.
#
# This is particularly useful when the model produces rich time series
# output and it is unclear which moments or transformations are most
# informative for identification.
#
# Reference: Cranmer et al. (2020), Chen et al. (2021)
# =============================================================================

if not TORCH_AVAILABLE:
    # Provide a stub so the module is importable without torch
    class _NNModuleStub:
        pass
    _BaseClass = _NNModuleStub
else:
    _BaseClass = nn.Module


class LearnedSummaryStatistics(_BaseClass):
    """
    Neural network that learns to compress high-dimensional simulation
    output into a low-dimensional summary statistic vector that is
    maximally informative about the parameters θ.

    Architecture: The network processes the raw time series output
    through 1D convolutions (to capture temporal patterns) followed
    by fully connected layers to produce a fixed-length embedding.

    This embedding replaces the manually designed observer function
    and can be trained jointly with the SNPE density estimator.

    Usage with macrocalib:
        # After training the embedding network:
        def learned_observer(simulation):
            raw = extract_raw_timeseries(simulation)
            with torch.no_grad():
                summary = embedding_net(torch.tensor(raw))
            return summary.numpy()

        sampler = Sampler(..., observer=learned_observer)
    """

    def __init__(
        self,
        n_timesteps: int = 15,
        n_series: int = 7,
        embedding_dim: int = 16,
    ):
        """
        Parameters
        ----------
        n_timesteps : int
            Number of simulation periods (t_max in the configuration).
        n_series : int
            Number of raw time series tracked (e.g., unemployment_rate,
            vacancy_rate, hires, quits, firings, wages, growth).
        embedding_dim : int
            Dimensionality of the learned summary statistic vector.
        """
        if TORCH_AVAILABLE:
            super().__init__()
        self.n_timesteps = n_timesteps
        self.n_series = n_series

        if TORCH_AVAILABLE:
            # Temporal feature extractor (1D convolution over time)
            self.temporal_encoder = nn.Sequential(
                nn.Conv1d(n_series, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),  # Pool over time dimension
            )

            # Summary statistic head
            self.summary_head = nn.Sequential(
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, embedding_dim),
            )

    def forward(self, x):
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, n_series, n_timesteps) — raw simulation time series.

        Returns
        -------
        torch.Tensor
            Shape (batch, embedding_dim) — learned summary statistics.
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for forward pass")
        temporal_features = self.temporal_encoder(x)  # (batch, 64, 1)
        temporal_features = temporal_features.squeeze(-1)  # (batch, 64)
        summary = self.summary_head(temporal_features)  # (batch, embedding_dim)
        return summary


def extract_raw_timeseries(simulation) -> np.ndarray:
    """
    Extract raw time series from a simulation for the learned
    summary statistics network.

    Unlike the manually designed observer, this extracts ALL available
    labour market time series without pre-selecting moments, allowing
    the neural network to learn which features are most informative.

    Parameters
    ----------
    simulation : macromodel.simulation.Simulation
        A completed simulation.

    Returns
    -------
    np.ndarray
        Shape (n_series, n_timesteps) array of raw time series.
    """
    economy_ts = simulation.economies[0].ts
    labour_market_ts = simulation.economies[0].labour_market.ts

    series = np.array([
        np.array(economy_ts.all("unemployment_rate")).flatten(),
        np.array(economy_ts.all("vacancy_rate")).flatten(),
        np.array(economy_ts.all("participation_rate")).flatten(),
        np.array(labour_market_ts.all("num_individuals_newly_joining")).flatten(),
        np.array(labour_market_ts.all("num_individuals_newly_randomly_fired")).flatten(),
        np.array(labour_market_ts.all("num_individuals_newly_randomly_quit")).flatten(),
        np.array(economy_ts.all("total_compensation_of_employees")).flatten(),
    ])

    return series


def create_learned_observer(
    embedding_net,
) -> Callable:
    """
    Wrap the learned summary statistics network into an observer function
    compatible with the macrocalib Sampler.

    Parameters
    ----------
    embedding_net : LearnedSummaryStatistics
        A trained embedding network.

    Returns
    -------
    Callable[[Simulation], np.ndarray]
        Observer function for the Sampler.
    """
    embedding_net.eval()

    def observer(simulation) -> np.ndarray:
        raw = extract_raw_timeseries(simulation)
        with torch.no_grad():
            raw_tensor = torch.tensor(raw, dtype=torch.float32).unsqueeze(0)
            summary = embedding_net(raw_tensor)
        return summary.squeeze(0).numpy()

    return observer


# =============================================================================
# TECHNIQUE 5: MULTI-ROUND SEQUENTIAL ESTIMATION (SNPE-C / TSNPE)
# =============================================================================
#
# Instead of running a single round of SNPE with samples from the prior,
# use multiple rounds where each round focuses the prior on regions of
# parameter space that are consistent with the observed data.
#
# This is more sample-efficient and helps resolve identifiability by
# concentrating computational effort on the high-posterior-density region.
#
# Reference: Greenberg et al. (2019) SNPE-C, Deistler et al. (2022) TSNPE
# =============================================================================

def multi_round_snpe_training(
    sampler,
    observed_data: np.ndarray,
    prior_sampler: Callable[[int], np.ndarray],
    n_rounds: int = 3,
    n_simulations_per_round: int = 5000,
    prior_bounds: Optional[np.ndarray] = None,
) -> object:
    """
    Multi-round SNPE (Sequential Neural Posterior Estimation) training.

    In each round:
    1. Sample parameters from the proposal (prior in round 1, truncated
       posterior in subsequent rounds)
    2. Run simulations and collect observables
    3. Train the neural density estimator
    4. Use the posterior as the proposal for the next round

    This focuses computation on the identifiable region of parameter
    space, improving resolution along the equivalence manifold.

    Parameters
    ----------
    sampler : macrocalib.sampler.Sampler
        The configured Sampler instance.
    observed_data : np.ndarray
        Real-world observables matching the observer function output.
    prior_sampler : Callable[[int], np.ndarray]
        Prior sampler function.
    n_rounds : int
        Number of sequential estimation rounds.
    n_simulations_per_round : int
        Simulations per round.
    prior_bounds : np.ndarray, optional
        Shape (n_params, 2), used for truncation.

    Returns
    -------
    posterior
        The final trained posterior distribution.

    Reference
    ---------
    Greenberg et al. (2019). "Automatic Posterior Transformation for
    Likelihood-Free Inference." ICML.
    """
    from sbi.inference import SNPE
    from sbi.utils import BoxUniform

    observed_tensor = torch.tensor(observed_data, dtype=torch.float32)

    if prior_bounds is not None:
        sbi_prior = BoxUniform(
            low=torch.tensor(prior_bounds[:, 0], dtype=torch.float32),
            high=torch.tensor(prior_bounds[:, 1], dtype=torch.float32),
        )
    else:
        raise ValueError("prior_bounds must be provided for multi-round SNPE")

    inference = SNPE(prior=sbi_prior)

    proposal = sbi_prior  # Start with the prior

    for round_idx in range(n_rounds):
        print(f"\n--- Round {round_idx + 1}/{n_rounds} ---")

        # Sample parameters from the proposal
        if round_idx == 0:
            thetas = prior_sampler(n_simulations_per_round)
        else:
            # Sample from the current posterior (focused on plausible region)
            thetas = proposal.sample((n_simulations_per_round,)).numpy()

        # Run simulations
        print(f"  Running {n_simulations_per_round} simulations...")
        model = sampler.instantiate_model()
        sim_fn = sampler.simulator_from_model(model)
        simulations = np.array([sim_fn(theta) for theta in thetas])

        # Convert to tensors
        theta_tensor = torch.tensor(thetas, dtype=torch.float32)
        sim_tensor = torch.tensor(simulations, dtype=torch.float32)

        # Train on this round's data
        inference = inference.append_simulations(theta_tensor, sim_tensor, proposal=proposal)
        density_estimator = inference.train()

        # Build posterior for next round's proposal
        posterior = inference.build_posterior(density_estimator)
        proposal = posterior.set_default_x(observed_tensor)

        # Diagnostic: check posterior concentration
        samples = posterior.sample((5000,), x=observed_tensor).numpy()
        print(f"  Posterior std per parameter: {np.std(samples, axis=0)}")

    print(f"\nMulti-round training complete after {n_rounds} rounds.")
    return posterior


# =============================================================================
# INTEGRATION EXAMPLE: Combining all techniques
# =============================================================================

def example_integration():
    """
    Example showing how to combine all five techniques in the
    existing macrocalib pipeline.

    This is a template — actual execution requires the full macromodel
    environment and data.
    """
    print("=" * 70)
    print("INTEGRATED CLASS I MITIGATION PIPELINE")
    print("=" * 70)
    print()
    print("Step 1: Define enriched observer (Technique 1)")
    print("  → Uses flow decomposition to break observational equivalence")
    print("  → Observer vector: 15 elements (stocks + flows + moments)")
    print()
    print("Step 2: Create informative prior (Technique 3)")
    print("  → Constrained by OECD institutional data")
    print("  → Reduces prior volume, anchors parameters externally")
    print()
    print("Step 3: Configure multi-round SNPE (Technique 5)")
    print("  → 3 rounds, 5000 simulations/round")
    print("  → Each round focuses on plausible parameter region")
    print()
    print("Step 4: Run calibration")
    print("  → sampler = Sampler(..., observer=enriched_labour_market_observer)")
    print("  → posterior = multi_round_snpe_training(sampler, ...)")
    print()
    print("Step 5: Run diagnostics (Technique 2)")
    print("  → Check posterior concentration ratios")
    print("  → Check pairwise correlations for compensation patterns")
    print("  → Run SBC for posterior validation")
    print()
    print("Step 6 (optional): Replace observer with learned embeddings (Technique 4)")
    print("  → Train embedding network on simulation data")
    print("  → May discover informative features missed by manual design")
    print()

    # --- Pseudo-code for the actual pipeline ---
    """
    from macrocalib.sampler import Sampler

    # Technique 1: Enriched observer
    observer = enriched_labour_market_observer

    # Technique 3: Informative prior
    prior = create_informative_prior(country="GBR")

    # Create sampler
    sampler = Sampler.default(
        configuration_updater=my_configuration_updater,
        observer=observer,
        pickle_path="path/to/data.pkl",
        country_conf_path="path/to/config.yml",
    )

    # Technique 5: Multi-round training
    prior_bounds = np.array([
        [0.001, 0.05],    # random_firing_probability
        [0.1, 5.0],       # quitting_temperature
        [0.3, 1.0],       # hiring_speed
        [0.0, 0.5],       # firing_cost_fraction
    ])

    real_data = load_real_observables()  # Must match observer output format

    posterior = multi_round_snpe_training(
        sampler=sampler,
        observed_data=real_data,
        prior_sampler=prior,
        n_rounds=3,
        n_simulations_per_round=5000,
        prior_bounds=prior_bounds,
    )

    # Technique 2: Diagnostics
    diag = IdentifiabilityDiagnostics(posterior, prior_bounds)
    report = diag.full_report(
        observed_data=torch.tensor(real_data, dtype=torch.float32),
        param_names=[
            "random_firing_prob",
            "quitting_temperature",
            "hiring_speed",
            "firing_cost_fraction",
        ],
    )
    """


if __name__ == "__main__":
    example_integration()
