"""Vector Autoregressive (VAR) Forecasting:

This module provides a VAR forecaster to compare with the main model. It
initialises based on the current model configuration. This is based on the
comparison VAR used in Poledna et al (2023), available in the supplmentary
materials at https://doi.org/10.5281/zenodo.7271551.

# To run this VAR model for all countries, add this to your run_model file:
```python
from macromodel.util.var import VARCompare

var_results = VARCompare.run_multiple_countries(
    data_wrapper=data,
    configuration=configuration,  # Pass the entire configuration object
)
var_results.to_csv("./output/var_output.csv")
```
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

# Order used by prepare_data. Consumption and investment growth are differenced
# once before the stationarity check; any column that still fails is differenced again.
VAR_VARIABLES = (
    "real_gdp_growth",
    "inflation",
    "real_consumption",
    "real_investment",
)
MANDATORY_DIFF = ("real_consumption", "real_investment")
_MINIMUM_OBSERVATIONS = 10


class VARCompare:
    """Vector Autoregressive (VAR) forecaster.

    Implements multivariate time series forecasting using VAR models,
    supporting multiple variables and simulation paths.

    Attributes:
        var_lags (int): Number of lags in the VAR model
        country (str): Country code for the forecast
        model (VAR): Fitted VAR model
    """

    def __init__(self, var_lags: int = 2, country: str = None):
        """Initialize VAR forecaster.

        Args:
            var_lags (int, optional): Number of lags in the VAR model. Defaults to 2.
            country (str, optional): Country code. Defaults to None.
        """
        self.var_lags = var_lags
        self.country = country
        self.model = None
        self.data = None

    def fit(self, data: pd.DataFrame) -> "VARCompare":
        """Fit the VAR model to the data.

        Args:
            data (pd.DataFrame): Time series data with variables as columns

        Returns:
            VARCompare: Self for method chaining
        """
        self.data = data
        self.model = VAR(data)
        self.model = self.model.fit(self.var_lags)
        return self

    def forecast(self, data: np.ndarray, t: int = 1, assume_zero_noise: bool = False) -> np.ndarray:
        """Generate VAR forecasts.

        Args:
            data (np.ndarray): Historical time series (unused if model is fitted)
            t (int, optional): Forecast horizon. Defaults to 1.
            assume_zero_noise (bool, optional): Whether to suppress stochastic
                components. Defaults to False.

        Returns:
            np.ndarray: Forecasted values
        """
        if self.model is None:
            raise ValueError("Model must be fitted before forecasting")

        if assume_zero_noise:
            # Use deterministic forecast
            forecast = self.model.forecast(self.data.values[-self.var_lags :], steps=t)
        else:
            # Use stochastic simulation
            forecast = self.model.simulate_var(steps=t)[0]

        return forecast

    def simulate(self, horizon: int = 20, num_paths: int = 500) -> pd.DataFrame:
        """Generate multiple simulation paths.

        Args:
            horizon (int, optional): Number of periods to simulate. Defaults to 20.
            num_paths (int, optional): Number of simulation paths. Defaults to 500.

        Returns:
            pd.DataFrame: Simulated values with columns for variable, period, and value
        """
        if self.model is None:
            raise ValueError("Model must be fitted before simulation")

        # Generate multiple simulation paths by calling simulate_var multiple times
        all_sims = []
        for _ in range(num_paths):
            sim = self.model.simulate_var(steps=horizon)
            all_sims.append(sim)

        # Convert to numpy array for easier indexing
        sims = np.array(all_sims)

        results = []
        for path in range(num_paths):
            for period in range(horizon):
                for var_idx, var_name in enumerate(self.data.columns):
                    results.append(
                        {
                            "country": self.country,
                            "variable": var_name,
                            "period": period,
                            "value": sims[path, period, var_idx],
                        }
                    )

        return pd.DataFrame(results)

    @staticmethod
    def check_stationarity(series: pd.Series, alpha: float = 0.05) -> bool:
        """Check if a time series is stationary using Augmented Dickey-Fuller test.

        Args:
            series (pd.Series): Time series to test
            alpha (float, optional): Significance level. Defaults to 0.05.

        Returns:
            bool: True if series is stationary, False otherwise
        """
        result = adfuller(series.dropna())
        return result[1] < alpha

    @staticmethod
    def prepare_data(data_wrapper, country: str) -> pd.DataFrame:
        """Prepare time series data for VAR modeling.

        Args:
            data_wrapper: DataWrapper instance containing country data
            country (str): Country code

        Returns:
            pd.DataFrame: Prepared time series data
        """
        standardized, state = transform_var_frame(raw_var_frame(data_wrapper, country), country=country)
        modeled = standardized * state.stds + state.means
        corr_matrix = modeled.corr()
        if (corr_matrix.abs() > 0.95).any().any():
            print(f"Warning: High correlation detected in data for country {country}")
            print("Correlation matrix:")
            print(corr_matrix)
        return standardized

    @staticmethod
    def run_multiple_countries(data_wrapper, configuration, num_paths: int = 500, var_lags: int = 2) -> pd.DataFrame:
        """Run VAR model for multiple countries and combine results.

        Args:
            data_wrapper: DataWrapper instance containing country data
            configuration: SimulationConfiguration object containing country_configurations and t_max
            num_paths (int, optional): Number of simulation paths. Defaults to 500.
            var_lags (int, optional): Number of lags in the VAR model. Defaults to 2.

        Returns:
            pd.DataFrame: Combined simulation results for all countries
        """
        countries = list(configuration.country_configurations.keys())
        horizon = configuration.t_max
        all_results = []

        for country in countries:
            try:
                data = VARCompare.prepare_data(data_wrapper, country)
                forecaster = VARCompare(var_lags=var_lags, country=country)
                forecaster.fit(data)
                results = forecaster.simulate(horizon=horizon, num_paths=num_paths)
                all_results.append(results)

            except Exception as e:
                print(f"Error processing country {country}: {str(e)}")
                continue

        if not all_results:
            raise ValueError("No countries were successfully processed")

        return pd.concat(all_results, ignore_index=True)


@dataclass(frozen=True)
class VARTransform:
    """Scale and difference history needed to turn a VAR forecast back into growth rates."""

    means: pd.Series
    stds: pd.Series
    adf_differenced: tuple[str, ...]
    last_growth: pd.Series
    last_pre_adf: pd.Series
    pre_adf: pd.DataFrame
    estimation_end: pd.Timestamp

    def with_anchors(self, last_growth, last_pre_adf) -> "VARTransform":
        """Same transform, with the levels used to integrate a later slice."""
        return VARTransform(
            means=self.means,
            stds=self.stds,
            adf_differenced=self.adf_differenced,
            last_growth=pd.Series(last_growth, index=self.means.index, dtype=float),
            last_pre_adf=pd.Series(last_pre_adf, dtype=float),
            pre_adf=self.pre_adf,
            estimation_end=self.estimation_end,
        )


@dataclass(frozen=True)
class VARForecast:
    """Growth-rate forecast. ``mean`` is noise-free. ``paths`` are conditional simulations.

    ``paths`` has shape ``(num_paths, horizon, n_variables)`` in ``VAR_VARIABLES`` order.
    Dates on ``mean`` are quarter starts, and the first date is the origin. The
    estimation sample ends strictly before that origin.
    """

    mean: pd.DataFrame
    paths: np.ndarray
    estimation_end: pd.Timestamp
    origin: pd.Timestamp


def raw_var_frame(data_wrapper, country: str) -> pd.DataFrame:
    """National-accounts growth rates and PPI inflation, one column per VAR variable."""
    country_data = data_wrapper.synthetic_countries[country]
    national_accounts = country_data.exogenous_data.national_accounts
    inflation = country_data.exogenous_data.inflation
    frame = pd.DataFrame(
        {
            "real_gdp_growth": national_accounts["Real GDP (Growth)"],
            "inflation": inflation["PPI Inflation"],
            "real_consumption": national_accounts["Real Household Consumption (Growth)"],
            "real_investment": national_accounts["Gross Fixed Capital Formation (Growth)"],
        }
    )
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def _insufficient_message(country: str | None) -> str:
    if country:
        return f"Insufficient data points for country {country}. Need at least {_MINIMUM_OBSERVATIONS} observations."
    return f"Insufficient data points. Need at least {_MINIMUM_OBSERVATIONS} observations."


def transform_var_frame(raw: pd.DataFrame, country: str | None = None) -> tuple[pd.DataFrame, VARTransform]:
    """Difference and standardize the way ``prepare_data`` does, and keep the inverse.

    The returned frame is what ``VARCompare.fit`` expects. ``VARTransform`` records
    the sample moments and which columns were differenced, so a forecast in that
    space can be turned back into quarterly growth rates.
    """
    # Difference consumption and investment first, then fill, matching prepare_data.
    data = raw.loc[:, list(VAR_VARIABLES)].copy().sort_index()
    levels = data.ffill().bfill().replace([np.inf, -np.inf], np.nan).ffill().bfill()
    for column in MANDATORY_DIFF:
        data[column] = data[column].diff()
    data = data.ffill().bfill()
    data = data.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    if len(data) < _MINIMUM_OBSERVATIONS:
        raise ValueError(_insufficient_message(country))
    pre_adf = data.copy()

    where = f" for {country}" if country else ""
    adf_differenced: list[str] = []
    for column in data.columns:
        if not VARCompare.check_stationarity(data[column]):
            print(f"Warning: {column} is not stationary{where}, differencing...")
            data[column] = data[column].diff().dropna()
            adf_differenced.append(column)
            if not VARCompare.check_stationarity(data[column]):
                print(f"Warning: Differenced {column} is still not stationary{where}")

    data = data.dropna()
    if data.empty or len(data) < _MINIMUM_OBSERVATIONS:
        raise ValueError(_insufficient_message(country))

    means = data.mean()
    stds = data.std()
    if stds.isna().any() or (stds == 0).any():
        raise ValueError("A VAR variable has zero variance after transformation.")
    standardized = (data - means) / stds
    end = data.index[-1]
    state = VARTransform(
        means=means,
        stds=stds,
        adf_differenced=tuple(adf_differenced),
        last_growth=levels.loc[end].astype(float),
        last_pre_adf=pre_adf.loc[end].astype(float),
        pre_adf=pre_adf,
        estimation_end=pd.Timestamp(end),
    )
    return standardized, state


def _unstandardize(values: np.ndarray, state: VARTransform) -> np.ndarray:
    """Map z-scores back to the units of the differenced estimation sample."""
    values = np.asarray(values, dtype=float)
    return values * state.stds.to_numpy() + state.means.to_numpy()


def to_growth_rates(modeled: np.ndarray, state: VARTransform) -> np.ndarray:
    """Invert standardization's differences. ``modeled`` is in pre-standard units.

    Accepts shape ``(horizon, n_variables)`` or ``(paths, horizon, n_variables)``.
    """
    modeled = np.asarray(modeled, dtype=float)
    squeeze = modeled.ndim == 2
    if squeeze:
        modeled = modeled[np.newaxis, ...]
    if modeled.ndim != 3:
        raise ValueError("modeled forecast must have shape (horizon, variables) or (paths, horizon, variables)")

    out = np.empty_like(modeled, dtype=float)
    for j, name in enumerate(state.means.index):
        series = modeled[:, :, j]
        if name in state.adf_differenced:
            series = np.cumsum(series, axis=1) + float(state.last_pre_adf[name])
        if name in MANDATORY_DIFF:
            series = np.cumsum(series, axis=1) + float(state.last_growth[name])
        out[:, :, j] = series
    return out[0] if squeeze else out


def forecast_from_origin(
    raw: pd.DataFrame,
    origin,
    horizon: int,
    num_paths: int = 500,
    seed: int = 0,
    var_lags: int = 2,
    country: str | None = None,
) -> VARForecast:
    """Fit on quarters strictly before ``origin`` and forecast ``horizon`` quarters.

    The noise-free path uses ``VARCompare.forecast(..., assume_zero_noise=True)``.
    Simulation paths are conditional on the last ``var_lags`` estimation
    observations. Both are returned as quarterly growth rates, not z-scores.
    ``num_paths=0`` skips the simulations.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if num_paths < 0:
        raise ValueError("num_paths must be non-negative")

    origin = pd.Timestamp(origin)
    sample = raw.loc[raw.index < origin]
    standardized, state = transform_var_frame(sample, country=country)
    if len(standardized) <= var_lags:
        raise ValueError(
            f"Estimation sample has {len(standardized)} observations, which is not longer than {var_lags} lags."
        )

    forecaster = VARCompare(var_lags=var_lags, country=country)
    forecaster.fit(standardized)
    mean_z = np.asarray(
        forecaster.forecast(standardized.to_numpy(), t=horizon, assume_zero_noise=True),
        dtype=float,
    )
    dates = pd.date_range(origin, periods=horizon, freq="QS")
    mean = pd.DataFrame(
        to_growth_rates(_unstandardize(mean_z, state), state),
        index=dates,
        columns=list(VAR_VARIABLES),
    )

    if num_paths == 0:
        paths = np.empty((0, horizon, len(VAR_VARIABLES)))
    else:
        simulated = forecaster.model.simulate_var(
            steps=horizon + var_lags,
            initial_values=standardized.to_numpy()[-var_lags:],
            nsimulations=num_paths,
            seed=seed,
        )
        future = np.asarray(simulated)[:, var_lags:, :]
        paths = to_growth_rates(_unstandardize(future, state), state)

    return VARForecast(mean=mean, paths=paths, estimation_end=state.estimation_end, origin=origin)
