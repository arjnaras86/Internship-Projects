
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def generate_synthetic_monthly_default_rates(n_months=60):
    """FAKE monthly default rates for testing.

    Replace with real monthly default rates, e.g.:
    - Aggregate loan-level data: defaults / funded each month
    - External consumer credit delinquency series (FRED, etc.)
    """
    rng = np.random.default_rng(0)
    base = 0.05
    shocks = rng.normal(0, 0.01, n_months).cumsum()
    series = base + shocks
    series = np.clip(series, 0.01, 0.25)

    idx = pd.date_range("2019-01-01", periods=n_months, freq="M")
    return pd.Series(series, index=idx, name="default_rate")


def main():
    default_rate = generate_synthetic_monthly_default_rates()

    model = ARIMA(default_rate, order=(1, 1, 1)).fit()
    forecast = model.forecast(12)

    print("Historical default rates:")
    print(default_rate.tail())
    print("\n12-month ahead default-rate forecast:")
    print(forecast)


if __name__ == "__main__":
    main()
