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
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller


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
        country_data = data_wrapper.synthetic_countries[country]

        data = pd.DataFrame(
            {
                "real_gdp_growth": country_data.exogenous_data.national_accounts["Real GDP (Growth)"],
                "inflation": country_data.exogenous_data.inflation["PPI Inflation"],
                "real_consumption": country_data.exogenous_data.national_accounts[
                    "Real Household Consumption (Growth)"
                ],
                "real_investment": country_data.exogenous_data.national_accounts[
                    "Gross Fixed Capital Formation (Growth)"
                ],
            }
        )

        # Take first differences of real consumption and real investment
        data["real_consumption"] = data["real_consumption"].diff()
        data["real_investment"] = data["real_investment"].diff()

        # Handle missing values
        data = data.ffill().bfill()
        data = data.replace([np.inf, -np.inf], np.nan).ffill().bfill()

        # Ensure sufficient data points
        if len(data) < 10:
            raise ValueError(f"Insufficient data points for country {country}. Need at least 10 observations.")

        # Check stationarity and difference if necessary
        for col in data.columns:
            if not VARCompare.check_stationarity(data[col]):
                print(f"Warning: {col} is not stationary for {country}, differencing...")
                data[col] = data[col].diff().dropna()
                if not VARCompare.check_stationarity(data[col]):
                    print(f"Warning: Differenced {col} is still not stationary for {country}")

        # Drop NaN values and check multicollinearity
        data = data.dropna()
        corr_matrix = data.corr()
        if (corr_matrix.abs() > 0.95).any().any():
            print(f"Warning: High correlation detected in data for country {country}")
            print("Correlation matrix:")
            print(corr_matrix)

        # Standardize data
        data = (data - data.mean()) / data.std()

        return data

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
