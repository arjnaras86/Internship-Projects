
import numpy as np
import pandas as pd
import yfinance as yf


def download_prices(ticker, start="2018-01-01", end=None):
    data = yf.download(ticker, start=start, end=end)["Adj Close"]
    return data.dropna()


def compute_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()


def build_synthetic_event_dates(prices: pd.Series, n_events=6):
    """FAKE event dates for testing.

    Replace this with real event dates, e.g.:
    - Earnings dates from Yahoo Finance / Nasdaq
    - FDA decision dates from public filings or APIs
    """
    rng = np.random.default_rng(0)
    possible_dates = prices.index[50:-50]
    chosen_idx = rng.choice(len(possible_dates), size=n_events, replace=False)
    event_dates = sorted(possible_dates[chosen_idx])
    return list(event_dates)


def event_window(returns: pd.Series, event_date, window=10):
    idx = returns.index.get_loc(event_date, method="nearest")
    start = max(0, idx - window)
    end = min(len(returns) - 1, idx + window)
    window_series = returns.iloc[start : end + 1]
    rel_days = np.arange(start - idx, end - idx + 1)
    return pd.Series(window_series.values, index=rel_days)


def main():
    ticker = "XBI"
    prices = download_prices(ticker)
    returns = compute_returns(prices)

    event_dates = build_synthetic_event_dates(prices)

    all_windows = []
    for d in event_dates:
        w = event_window(returns, d, window=10)
        all_windows.append(w)

    df = pd.concat(all_windows, axis=1)
    df.columns = [f"event_{i+1}" for i in range(len(event_dates))]

    avg_abnormal = df.mean(axis=1)

    print(f"Events used for {ticker}:")
    for d in event_dates:
        print(" -", d.date())

    print("\nAverage return around events (day offset -> avg return):")
    print(avg_abnormal.round(4))


if __name__ == "__main__":
    main()
