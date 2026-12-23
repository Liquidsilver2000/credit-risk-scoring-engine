"""Generate a deterministic, fictional household-level lending dataset.

The latent default equation is deliberately *not* included in the exported
predictors. Only the simulated 12-month outcome is used as the target.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "annual_income",
    "credit_utilization",
    "arrears_24m",
    "on_time_payment_rate",
    "history_length_months",
    "debt_to_income",
]

REQUIRED_COLUMNS = [
    "application_id",
    "household_id",
    *FEATURE_COLUMNS,
    "income_band",
    "outcome_12m",
    "split",
]


def generate_applications(seed: int = 42, n_rows: int = 12_000) -> pd.DataFrame:
    """Return one fictional application per household with a noisy outcome.

    Parameters
    ----------
    seed:
        Controls every random draw and therefore reproduces the full sample.
    n_rows:
        Number of households. The UI exposes bounded choices; the function
        accepts a wider range for tests and notebook exploration.
    """
    if not 1 <= seed <= 999_999:
        raise ValueError("seed must be between 1 and 999,999")
    if not 500 <= n_rows <= 100_000:
        raise ValueError("n_rows must be between 500 and 100,000")

    rng = np.random.default_rng(seed)
    annual_income = np.clip(
        rng.lognormal(mean=np.log(65_000), sigma=0.52, size=n_rows),
        18_000,
        250_000,
    ).round(0)
    utilization = np.clip(rng.beta(2.2, 4.0, size=n_rows), 0.01, 1.25)
    arrears = np.clip(
        rng.poisson(np.clip(0.15 + 1.25 * utilization**2, 0.05, 2.0)),
        0,
        12,
    ).astype(int)
    on_time_rate = np.clip(
        0.985 - 0.033 * arrears - 0.075 * np.maximum(utilization - 0.70, 0) + rng.normal(0, 0.018, n_rows),
        0.55,
        1.0,
    )
    history_months = np.clip(rng.gamma(shape=3.0, scale=24.0, size=n_rows), 1, 360).round(0)
    debt_to_income = np.clip(
        0.08
        + 0.34 * utilization
        + 0.026 * arrears
        - 0.12 * (annual_income - 65_000) / 185_000
        + rng.normal(0, 0.075, n_rows),
        0.02,
        1.20,
    )

    # Simulator truth: an unobserved household shock adds noise that no model
    # receives as a predictor. This keeps the simulation honest but imperfect.
    unobserved_household_shock = rng.normal(0, 0.70, n_rows)
    latent_log_odds = (
        -2.75
        - 0.000011 * (annual_income - 65_000)
        + 2.35 * (utilization - 0.40)
        + 0.43 * arrears
        - 5.2 * (on_time_rate - 0.90)
        - 0.008 * (history_months - 60)
        + 2.15 * (debt_to_income - 0.35)
        + unobserved_household_shock
    )
    simulator_probability = 1 / (1 + np.exp(-latent_log_odds))
    outcome = rng.binomial(1, simulator_probability).astype(int)

    income_band = pd.cut(
        annual_income,
        bins=[0, 40_000, 70_000, 100_000, np.inf],
        labels=["Under $40k", "$40k–$70k", "$70k–$100k", "$100k+"],
        right=False,
    ).astype(str)

    frame = pd.DataFrame(
        {
            "application_id": [f"APP-{i:06d}" for i in range(1, n_rows + 1)],
            "household_id": [f"HH-{i:06d}" for i in range(1, n_rows + 1)],
            "annual_income": annual_income.astype(int),
            "credit_utilization": utilization.round(6),
            "arrears_24m": arrears,
            "on_time_payment_rate": on_time_rate.round(6),
            "history_length_months": history_months.astype(int),
            "debt_to_income": debt_to_income.round(6),
            "income_band": income_band,
            "outcome_12m": outcome,
        }
    )
    return split_applications(frame, seed=seed)


def split_applications(frame: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Add disjoint stratified train/validation/test labels (60%/20%/20%)."""
    required = {"application_id", "household_id", "outcome_12m"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame["household_id"].nunique() != len(frame):
        raise ValueError("Each household may appear only once")

    indices = np.arange(len(frame))
    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=0.40,
        random_state=seed,
        stratify=frame["outcome_12m"],
    )
    validation_idx, test_idx = train_test_split(
        holdout_idx,
        test_size=0.50,
        random_state=seed + 1,
        stratify=frame.iloc[holdout_idx]["outcome_12m"],
    )
    split = np.full(len(frame), "", dtype=object)
    split[train_idx] = "train"
    split[validation_idx] = "validation"
    split[test_idx] = "test"
    result = frame.copy()
    result["split"] = pd.Categorical(split, categories=["train", "validation", "test"], ordered=True)
    return result


def main() -> None:
    """Optionally materialize a sample for inspection; the app generates in memory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=12_000)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_applications.csv"))
    args = parser.parse_args()
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    generate_applications(args.seed, args.rows).to_csv(output, index=False)
    print(f"Wrote {args.rows:,} fictional applications to {output}")


if __name__ == "__main__":
    main()
