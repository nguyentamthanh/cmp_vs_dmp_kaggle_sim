from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_cmp_dmp_events.csv"


def build_dataset(rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    platforms = rng.choice(["CMP", "DMP"], size=rows, p=[0.52, 0.48])
    segments = rng.choice(
        ["new_user", "returning_user", "vip", "price_sensitive", "inactive"],
        size=rows,
        p=[0.30, 0.28, 0.10, 0.22, 0.10],
    )
    channels = rng.choice(
        ["email", "paid_search", "paid_social", "display", "affiliate"],
        size=rows,
        p=[0.23, 0.25, 0.24, 0.18, 0.10],
    )
    devices = rng.choice(["mobile", "desktop", "tablet"], size=rows, p=[0.62, 0.31, 0.07])

    base_ctr = np.where(platforms == "CMP", 0.071, 0.060)
    channel_ctr_lift = pd.Series(channels).map(
        {
            "email": 0.018,
            "paid_search": 0.013,
            "paid_social": 0.009,
            "display": -0.010,
            "affiliate": 0.004,
        }
    ).to_numpy()
    segment_ctr_lift = pd.Series(segments).map(
        {
            "new_user": 0.004,
            "returning_user": 0.012,
            "vip": 0.022,
            "price_sensitive": 0.002,
            "inactive": -0.018,
        }
    ).to_numpy()
    ctr_prob = np.clip(base_ctr + channel_ctr_lift + segment_ctr_lift, 0.01, 0.22)
    clicked = rng.binomial(1, ctr_prob)

    base_cvr = np.where(platforms == "CMP", 0.105, 0.087)
    segment_cvr_lift = pd.Series(segments).map(
        {
            "new_user": -0.010,
            "returning_user": 0.012,
            "vip": 0.045,
            "price_sensitive": -0.003,
            "inactive": -0.032,
        }
    ).to_numpy()
    device_cvr_lift = pd.Series(devices).map({"mobile": -0.004, "desktop": 0.014, "tablet": 0.002}).to_numpy()
    conversion_prob = np.clip((base_cvr + segment_cvr_lift + device_cvr_lift) * clicked, 0, 0.35)
    converted = rng.binomial(1, conversion_prob)

    channel_cost = pd.Series(channels).map(
        {
            "email": 0.05,
            "paid_search": 0.58,
            "paid_social": 0.42,
            "display": 0.22,
            "affiliate": 0.31,
        }
    ).to_numpy()
    platform_cost_lift = np.where(platforms == "CMP", 1.06, 0.94)
    cost = np.round(rng.gamma(shape=2.0, scale=channel_cost * platform_cost_lift), 2)

    order_value_base = pd.Series(segments).map(
        {
            "new_user": 58,
            "returning_user": 76,
            "vip": 145,
            "price_sensitive": 49,
            "inactive": 42,
        }
    ).to_numpy()
    revenue = np.round(converted * rng.normal(order_value_base, 18).clip(12, 260), 2)

    dates = pd.date_range("2026-01-01", periods=120, freq="D")
    event_dates = rng.choice(dates, size=rows)

    df = pd.DataFrame(
        {
            "event_date": event_dates,
            "customer_id": [f"CUST_{i:06d}" for i in rng.integers(1, 3200, size=rows)],
            "platform": platforms,
            "segment": segments,
            "channel": channels,
            "device": devices,
            "impression": 1,
            "clicked": clicked,
            "converted": converted,
            "cost_usd": cost,
            "revenue_usd": revenue,
        }
    )
    df["profit_usd"] = (df["revenue_usd"] - df["cost_usd"]).round(2)
    return df.sort_values("event_date").reset_index(drop=True)


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    df.to_csv(DATA_PATH, index=False)
    print(f"Wrote {len(df):,} rows to {DATA_PATH}")


if __name__ == "__main__":
    main()
