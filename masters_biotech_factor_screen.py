
import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm


UNIVERSE = ["XBI", "XLV", "AMGN", "GILD", "REGN", "VRTX", "BIIB"]


def download_price_data(tickers, start="2018-01-01", end=None):
    data = yf.download(tickers, start=start, end=end)["Adj Close"]
    data = data.dropna()
    return data


def compute_factors(prices: pd.DataFrame) -> pd.DataFrame:
    returns = prices.pct_change().dropna()

    momentum_3m = prices.pct_change(63).iloc[-1]
    vol_1y = returns.std() * np.sqrt(252)

    spy = yf.download("SPY", start=prices.index[0])["Adj Close"].pct_change().dropna()
    betas = {}
    for t in prices.columns:
        r = returns[t].dropna()
        aligned_spy = spy.loc[r.index]
        X = sm.add_constant(aligned_spy.values)
        y = r.values
        model = sm.OLS(y, X).fit()
        betas[t] = model.params[1]
    beta = pd.Series(betas)

    factors = pd.DataFrame(
        {
            "momentum_3m": momentum_3m,
            "vol_1y": vol_1y,
            "beta_spy": beta,
        }
    )
    return factors


def score_stocks(factors: pd.DataFrame) -> pd.DataFrame:
    z = (factors - factors.mean()) / factors.std()
    factors["score"] = z["momentum_3m"] - z["vol_1y"] - 0.5 * z["beta_spy"]
    return factors.sort_values("score", ascending=False)


def main():
    prices = download_price_data(UNIVERSE)
    factors = compute_factors(prices)
    ranked = score_stocks(factors)

    print("\n=== Biotech / Healthcare Factor Scores ===")
    print(ranked.round(3))

    longs = ranked.tail(2).index.tolist()
    shorts = ranked.head(2).index.tolist()
    print("\nLong candidates:", longs)
    print("Short candidates:", shorts)


if __name__ == "__main__":
    main()
