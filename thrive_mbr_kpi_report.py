
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_synthetic_kpi_timeseries(n_months=24):
    """FAKE KPI time series (apps, approvals, funded, default_rate).

    Replace with real metrics from:
    - SQL queries feeding Metabase / dashboards
    - CSV exports of MBR KPIs
    """
    rng = np.random.default_rng(1)
    idx = pd.date_range("2023-01-01", periods=n_months, freq="M")

    apps = rng.integers(500, 2000, n_months)
    approval_rate = np.clip(rng.normal(0.6, 0.05, n_months), 0.4, 0.8)
    funded_rate = np.clip(rng.normal(0.4, 0.05, n_months), 0.25, 0.6)
    default_rate = np.clip(rng.normal(0.08, 0.01, n_months), 0.05, 0.15)

    df = pd.DataFrame(
        {
            "applications": apps,
            "approvals": (apps * approval_rate).astype(int),
            "funded": (apps * approval_rate * funded_rate).astype(int),
            "default_rate": default_rate,
        },
        index=idx,
    )
    return df


def plot_kpis(df: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(df.index, df["applications"], label="Applications")
    axes[0].plot(df.index, df["approvals"], label="Approvals")
    axes[0].set_ylabel("Volume")
    axes[0].legend()
    axes[0].set_title("Applications vs Approvals")

    axes[1].plot(df.index, df["funded"], label="Funded Loans")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    axes[1].set_title("Funded Loans")

    axes[2].plot(df.index, df["default_rate"], label="Default Rate")
    axes[2].set_ylabel("Rate")
    axes[2].legend()
    axes[2].set_title("Portfolio Default Rate")

    plt.tight_layout()
    plt.show()


def main():
    df = generate_synthetic_kpi_timeseries()
    print(df.tail())
    plot_kpis(df)


if __name__ == "__main__":
    main()
