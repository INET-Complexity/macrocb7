"""Per-iteration labour-market observer for parameter estimation.

Calibrating the labour-market parameters does not need the full simulation
state. It needs a short, fixed-length vector of summary statistics recorded at
every step, which is what :func:`observe_labour_market` returns and what
:class:`LabourMarketRecorder` accumulates over a run.

Keeping the recorded vector small matters: simulation-based inference draws
thousands of runs, and holding whole agent panels in memory for each of them is
what makes those sweeps infeasible.

The vector mixes two kinds of statistic. The stocks (unemployment, vacancies,
growth, inflation, participation) have empirical counterparts and can be matched
against real data. The gross worker flows (hires, quits, firings) exist only
inside the model, but they break the observational equivalence between parameter
sets that produce identical unemployment paths through different micro
mechanisms, so they sharpen the posterior even though nothing observes them.
``quit_fire_ratio`` is the most diagnostic of these, separating
``random_firing_probability`` from ``individuals_quitting_temperature``.

The ordering of ``LABOUR_MARKET_OBSERVABLES`` is the contract between this
observer and the empirical target file built by the labour-market data
extractor. Both sides index the same positions, so entries must never be
reordered or removed, only masked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from sbi4abm.models.macrocb7.macromodel.agents.individuals.individual_properties import ActivityStatus
from sbi4abm.models.macrocb7.macromodel.simulation import Simulation

LABOUR_MARKET_OBSERVABLES = (
    "unemployment_rate",
    "vacancy_rate",
    "total_growth",
    "cpi_inflation",
    "hiring_rate",
    "separation_rate",
    "quit_rate",
    "random_firing_rate",
    "targeted_firing_rate",
    "quit_fire_ratio",
    "job_reallocation_rate",
    "total_compensation",
    "participation_rate",
)

# Same layout as the empirical target built by the labour-market data extractor.
UNOBSERVED_OBSERVABLES = (
    "vacancy_rate",
    "hiring_rate",
    "separation_rate",
    "quit_rate",
    "random_firing_rate",
    "targeted_firing_rate",
    "quit_fire_ratio",
    "job_reallocation_rate",
)

AUXILIARY_SERIES = ("labour_force", "employment")

TRANSFORMS = {
    "unemployment_rate": "level",
    "total_growth": "growth",
    "cpi_inflation": "growth",
    "total_compensation": "growth",
    "participation_rate": "level",
}

OBSERVED_MASK = np.array(
    [name not in UNOBSERVED_OBSERVABLES for name in LABOUR_MARKET_OBSERVABLES],
    dtype=bool,
)

# Positions of the aggregate stocks, which have an empirical counterpart, and of
# the model-internal worker flows, which do not.
STOCK_INDICES = (0, 1, 2, 3, 10, 12)
FLOW_INDICES = (4, 5, 6, 7, 8, 9)
COMPENSATION_INDEX = 11

# Slot 11 carries the growth rate rather than the level: the ABM runs on a scaled
# population, so its nominal wage bill is not comparable with national accounts,
# whereas its rate of change is. The empirical target applies the same transform.
_ECONOMY_FIELDS = {
    "unemployment_rate": "unemployment_rate",
    "vacancy_rate": "vacancy_rate",
    "total_growth": "total_growth",
    "cpi_inflation": "cpi_inflation",
    "job_reallocation_rate": "job_reallocation_rate",
    "total_compensation": "total_compensation_of_employees_growth",
    "participation_rate": "participation_rate",
}


def _scalar(time_series, field: str) -> float:
    """Read the current value of a time series stored as a one-element list."""
    value = time_series.current(field)
    if isinstance(value, (list, tuple, np.ndarray)):
        return float(value[0])
    return float(value)


def observe_labour_market(simulation: Simulation, country_code: Optional[str] = None) -> np.ndarray:
    """Snapshot the labour-market statistics of the current simulation step.

    Call this at the end of an iteration, once the labour market has cleared and
    the economy aggregates have been recomputed, otherwise the flows and the
    stocks come from different steps.

    Args:
        simulation: The simulation to read, at its current step.
        country_code: Country to observe. Defaults to the only country present,
            which is the usual single-country calibration setup.

    Returns:
        np.ndarray: Vector of 13 floats ordered as ``LABOUR_MARKET_OBSERVABLES``.
    """
    if country_code is None:
        country = next(iter(simulation.countries.values()))
    else:
        country = simulation.countries[country_code]

    economy = country.economy.ts
    labour = country.labour_market.ts

    employed = _scalar(labour, "num_employed_individuals_before_clearing")
    # A zero denominator only happens in degenerate runs; the guard keeps the
    # observer returning finite values so the sampler can score them normally.
    employed_base = max(employed, 1.0)

    hires = _scalar(labour, "num_individuals_newly_joining")
    separations = _scalar(labour, "num_individuals_newly_leaving")
    quits = _scalar(labour, "num_individuals_newly_randomly_quit")
    random_firings = _scalar(labour, "num_individuals_newly_randomly_fired")
    targeted_firings = _scalar(labour, "num_individuals_newly_fired")

    values = {
        "hiring_rate": hires / employed_base,
        "separation_rate": separations / employed_base,
        "quit_rate": quits / employed_base,
        "random_firing_rate": random_firings / employed_base,
        "targeted_firing_rate": targeted_firings / employed_base,
        "quit_fire_ratio": quits / max(random_firings, 1.0),
    }
    for name, field in _ECONOMY_FIELDS.items():
        values[name] = _scalar(economy, field)

    return np.array([values[name] for name in LABOUR_MARKET_OBSERVABLES], dtype=float)


def observe_labour_market_auxiliary(
    simulation: Simulation,
    country_code: Optional[str] = None,
) -> np.ndarray:
    """Return auxiliary level series aligned with the empirical target file.

    ``labour_force`` counts economically active individuals using the same
    denominator as the model unemployment rate. ``employment`` follows the
    empirical identity ``labour_force * (1 - unemployment_rate)``.
    """
    if country_code is None:
        country = next(iter(simulation.countries.values()))
    else:
        country = simulation.countries[country_code]

    activity = country.individuals.states["Activity Status"]
    labour_force = float(
        np.sum(
            (activity == ActivityStatus.EMPLOYED)
            | (activity == ActivityStatus.UNEMPLOYED)
            | (activity == ActivityStatus.FIRM_INVESTOR)
            | (activity == ActivityStatus.BANK_INVESTOR)
        )
    )
    unemployment_rate = _scalar(country.economy.ts, "unemployment_rate")
    employment = labour_force * (1.0 - unemployment_rate)
    return np.array([labour_force, employment], dtype=float)


def _timesteps_to_dates(timesteps: Sequence[str]) -> np.ndarray:
    """Convert recorder labels such as ``2014-01`` into quarter-start dates."""
    dates = []
    for label in timesteps:
        if len(label) == 7:
            dates.append(pd.Timestamp(f"{label}-01"))
        else:
            dates.append(pd.Timestamp(label))
    return np.array(dates, dtype="datetime64[D]")


class LabourMarketRecorder:
    """Accumulate the labour-market observer vector over a simulation run.

    Instantiate once per run and read the collected path afterwards. Only the
    observer vector is kept, so memory grows as ``n_steps * 13`` floats
    regardless of population size.

    The recorder is itself a valid post-hook, which is the preferred way to use
    it: post-hooks run after every market has cleared and every metric has been
    updated, but before the timestep advances, so both the flows and the stocks
    come from the step being labelled.

    Pass ``output_path`` to write the path automatically on the last timestep of
    ``simulation.run()``:

        recorder = LabourMarketRecorder(
            country_code="FRA",
            output_path="/path/to/FRA_labour_market.npy",
        )
        simulation.posthooks.append(recorder)
        simulation.run()  # save() is called when t == t_max - 1

    Without ``output_path``, call :meth:`save` yourself after ``run()``.

    Calling :meth:`record` by hand after ``simulation.iterate(t)`` also works,
    but ``iterate`` advances the clock as its last action, so pass an explicit
    ``label`` if the timestep stamps matter.
    """

    def __init__(
        self,
        country_code: Optional[str] = None,
        output_path: Optional[Path | str] = None,
    ):
        self.country_code = country_code
        self.output_path = Path(output_path) if output_path is not None else None
        self.rows: list[np.ndarray] = []
        self.auxiliary_rows: list[np.ndarray] = []
        self.timesteps: list[str] = []
        self.saved_path: Optional[Path] = None

    def record(self, simulation: Simulation, label: Optional[str] = None) -> np.ndarray:
        """Observe the current step and append it to the stored path."""
        row = observe_labour_market(simulation, self.country_code)
        auxiliary = observe_labour_market_auxiliary(simulation, self.country_code)
        self.rows.append(row)
        self.auxiliary_rows.append(auxiliary)
        self.timesteps.append(label if label is not None else str(simulation.timestep))
        return row

    def __call__(self, simulation: Simulation, t: int, year: int, month: int) -> None:
        """Post-hook entry point, matching the signature used by ``run_posthooks``.

        Records the current step and, when ``output_path`` was set, writes the
        full path to disk on the final iteration of ``simulation.run()``.
        """
        self.record(simulation, label=f"{year}-{month:02d}")
        if self.output_path is not None and t == simulation.t_max - 1:
            self.saved_path = self.save(self.output_path)

    def to_array(self) -> np.ndarray:
        """Return the recorded observer path as a ``(n_steps, 13)`` array."""
        if not self.rows:
            return np.empty((0, len(LABOUR_MARKET_OBSERVABLES)), dtype=float)
        return np.vstack(self.rows)

    def auxiliary_to_array(self) -> np.ndarray:
        """Return the recorded auxiliary series as a ``(n_steps, 2)`` array."""
        if not self.auxiliary_rows:
            return np.empty((0, len(AUXILIARY_SERIES)), dtype=float)
        return np.vstack(self.auxiliary_rows)

    def to_payload(self) -> dict:
        """Return the recorded path in the same layout as the empirical ``y`` file."""
        return {
            "country": self.country_code,
            "frequency": "quarterly",
            "dates": _timesteps_to_dates(self.timesteps),
            "names": LABOUR_MARKET_OBSERVABLES,
            "data": self.to_array(),
            "observed_mask": OBSERVED_MASK.copy(),
            "transforms": TRANSFORMS,
            "auxiliary_names": AUXILIARY_SERIES,
            "auxiliary_data": self.auxiliary_to_array(),
            "timesteps": np.array(self.timesteps),
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Return the recorded path indexed by the simulation timestep."""
        return pd.DataFrame(
            self.to_array(),
            index=pd.Index(self.timesteps, name="timestep"),
            columns=list(LABOUR_MARKET_OBSERVABLES),
        )

    def save(self, path: Path | str, key: Optional[str] = None) -> Path:
        """Write the recorded path to disk, choosing the format from the suffix.

        ``.csv`` is the readable option, ``.npy`` mirrors the layout of the
        empirical target file so the simulated and observed paths load the same
        way, and ``.h5`` follows the convention of ``Simulation.shallow_hdf_save``
        by keying on the country.

        Args:
            path: Destination file. Parent directories are created as needed.
            key: HDF5 key, defaulting to the recorded country. Ignored otherwise.

        Returns:
            Path: The file that was written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()

        if suffix == ".csv":
            self.to_dataframe().to_csv(path)
        elif suffix == ".npy":
            payload = self.to_payload()
            np.save(path, payload, allow_pickle=True)
        elif suffix in (".h5", ".hdf5"):
            self.to_dataframe().to_hdf(path, key=key or self.country_code or "labour_market", mode="a")
        else:
            raise ValueError(f"Unsupported output format '{suffix}'. Use one of .csv, .npy, .h5.")

        return path

    def reset(self) -> None:
        """Discard the recorded path so the recorder can be reused."""
        self.rows.clear()
        self.auxiliary_rows.clear()
        self.timesteps.clear()
