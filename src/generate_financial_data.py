from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_financial_data.csv"

SECTOR_MAP = {
    "Technology": {"assets": ["AAPL", "MSFT", "GOOGL", "NVDA", "META"], "mu": 0.0012, "sigma": 0.025},
    "Healthcare": {"assets": ["JNJ", "PFE", "UNH", "ABBV", "MRK"], "mu": 0.0007, "sigma": 0.018},
    "Finance":    {"assets": ["JPM", "GS", "BAC", "V", "MA"],      "mu": 0.0009, "sigma": 0.022},
    "Energy":     {"assets": ["XOM", "CVX", "COP", "SLB", "OXY"],  "mu": 0.0005, "sigma": 0.028},
    "Consumer":   {"assets": ["AMZN", "WMT", "PG", "KO", "MCD"],   "mu": 0.0006, "sigma": 0.016},
}


def build_financial_dataset(rows_per_asset: int = 252, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=rows_per_asset, freq="B")
    records = []

    for sector, info in SECTOR_MAP.items():
        mu = info["mu"]
        sigma = info["sigma"]
        for asset in info["assets"]:
            base_price = rng.uniform(50, 500)
            price = base_price
            for t in range(rows_per_asset):
                daily_return = rng.normal(mu, sigma)
                shock = rng.exponential(0.5) * rng.choice([-1, 1], p=[0.1, 0.9]) if rng.random() < 0.05 else 0
                daily_return += shock * 0.01
                price *= (1 + daily_return)

                vol_30d = sigma + rng.uniform(-0.005, 0.005)
                records.append({
                    "date": dates[t],
                    "asset_id": asset,
                    "sector": sector,
                    "daily_return": round(daily_return, 6),
                    "price": round(price, 2),
                    "volume": int(rng.integers(1_000_000, 50_000_000)),
                    "market_cap_b": round(price * rng.uniform(0.5, 5.0), 2),
                    "pe_ratio": round(rng.uniform(8, 45), 2),
                    "dividend_yield": round(rng.uniform(0, 3.5), 2),
                    "beta": round(rng.uniform(0.5, 1.8), 3),
                    "volatility_30d": round(abs(vol_30d), 4),
                    "sharpe_30d": round(mu / max(abs(vol_30d), 0.001), 3),
                    "var_95": round(mu - 1.645 * abs(vol_30d), 4),
                    "cumulative_return": round((price / base_price) - 1, 6),
                })

    df = pd.DataFrame(records)
    return df.sort_values(["date", "sector", "asset_id"]).reset_index(drop=True)


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = build_financial_dataset()
    df.to_csv(DATA_PATH, index=False)
    print(f"Wrote {len(df):,} rows to {DATA_PATH}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Sectors: {df['sector'].nunique()}")
    print(f"Assets: {df['asset_id'].nunique()}")


if __name__ == "__main__":
    main()
