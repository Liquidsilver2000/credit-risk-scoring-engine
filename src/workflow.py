"""UI-independent settings, filtering, and reproducible export helpers."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

DEFAULT_SETTINGS: dict[str, Any] = {
    "seed": 42,
    "n_rows": 12_000,
    "model": "Logistic scorecard",
    "cutoff": 0.10,
    "workflow": "1 · Inputs",
    "result_filter": "All test applications",
    "selected_id": None,
}
MODEL_COLUMNS = {
    "Logistic scorecard": "logistic_probability",
    "Gradient boosting": "boosting_probability",
    "Naive baseline": "baseline_probability",
}


def reset_settings() -> dict[str, Any]:
    """Return fresh defaults so a caller cannot mutate the global reference."""
    return DEFAULT_SETTINGS.copy()


def settings_changes(current: dict[str, Any], reference: dict[str, Any] | None = None) -> list[str]:
    """Describe meaningful run/decision differences in plain language."""
    base = reset_settings() if reference is None else reference
    labels = {
        "seed": "random seed",
        "n_rows": "dataset size",
        "model": "model",
        "cutoff": "maximum predicted risk",
    }
    changes: list[str] = []
    for key, label in labels.items():
        if current.get(key) != base.get(key):
            before = base.get(key)
            after = current.get(key)
            if key == "cutoff":
                before = f"{float(before):.0%}"
                after = f"{float(after):.0%}"
            elif key == "n_rows":
                before = f"{int(before):,} applications"
                after = f"{int(after):,} applications"
            changes.append(f"{label}: {before} → {after}")
    return changes


def filter_results(results: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    """Filter scored records by the current decision without changing scores."""
    if filter_name == "All test applications":
        return results.copy()
    if filter_name == "Accepted":
        return results.loc[results["approved"]].copy()
    if filter_name == "Rejected":
        return results.loc[~results["approved"]].copy()
    if filter_name == "Observed defaults":
        return results.loc[results["outcome_12m"] == 1].copy()
    raise ValueError(f"Unknown result filter: {filter_name}")


def results_to_csv(results: pd.DataFrame) -> bytes:
    """Serialize filtered records as UTF-8 CSV with a stable column order."""
    ordered = [
        "application_id",
        "household_id",
        "split",
        "annual_income",
        "credit_utilization",
        "arrears_24m",
        "on_time_payment_rate",
        "history_length_months",
        "debt_to_income",
        "outcome_12m",
        "predicted_risk",
        "approved",
    ]
    missing = set(ordered).difference(results.columns)
    if missing:
        raise ValueError(f"Cannot export; missing columns: {sorted(missing)}")
    return results[ordered].to_csv(index=False, float_format="%.8f").encode("utf-8")


def settings_to_json(settings: dict[str, Any]) -> bytes:
    """Serialize reproducible run and decision settings as readable JSON."""
    payload = {
        "project": "Credit Risk Scoring Engine",
        "data_kind": "fictional synthetic applications",
        "settings": settings,
        "split": {"train": 0.60, "validation": 0.20, "test": 0.20},
        "woe": {"fit_partition": "train", "bins": 6, "smoothing": 0.5},
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
