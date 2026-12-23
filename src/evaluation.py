"""Probability, decision, calibration, and stress-test calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def probability_metrics(
    y_true: pd.Series | np.ndarray, probability: pd.Series | np.ndarray
) -> dict[str, float]:
    """Return threshold-independent metrics for one scored partition."""
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probability, dtype=float)
    if len(truth) != len(scores) or len(truth) == 0:
        raise ValueError("y_true and probability must be non-empty and equally sized")
    auc = roc_auc_score(truth, scores) if len(np.unique(truth)) == 2 else float("nan")
    return {
        "count": int(len(truth)),
        "observed_default_rate": float(truth.mean()),
        "mean_predicted_risk": float(scores.mean()),
        "brier": float(brier_score_loss(truth, scores)),
        "roc_auc": float(auc),
    }


def decision_metrics(
    y_true: pd.Series | np.ndarray,
    probability: pd.Series | np.ndarray,
    cutoff: float,
) -> dict[str, float | int]:
    """Evaluate approvals at a fixed cutoff, including empty-group N/A semantics."""
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be between 0 and 1")
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probability, dtype=float)
    if len(truth) != len(scores) or len(truth) == 0:
        raise ValueError("y_true and probability must be non-empty and equally sized")
    approved = scores <= cutoff
    accepted_count = int(approved.sum())
    accepted_defaults = int(truth[approved].sum())
    total_defaults = int(truth.sum())
    missed_defaults = int(truth[~approved].sum())
    return {
        "cutoff": float(cutoff),
        "accepted_count": accepted_count,
        "rejected_count": int((~approved).sum()),
        "approval_rate": float(approved.mean()),
        "accepted_defaults": accepted_defaults,
        "accepted_bad_rate": (float(accepted_defaults / accepted_count) if accepted_count else float("nan")),
        "missed_defaults": missed_defaults,
        "missed_default_rate": (float(missed_defaults / total_defaults) if total_defaults else float("nan")),
    }


def cutoff_curve(
    y_true: pd.Series | np.ndarray,
    probability: pd.Series | np.ndarray,
    extra_cutoffs: list[float] | None = None,
) -> pd.DataFrame:
    """Compute approval/default trade-offs across a reproducible cutoff grid."""
    extras = [] if extra_cutoffs is None else extra_cutoffs
    cutoffs = np.unique(np.clip(np.concatenate((np.linspace(0.0, 0.50, 101), extras)), 0, 1))
    return pd.DataFrame([decision_metrics(y_true, probability, float(c)) for c in cutoffs])


def calibration_table(
    y_true: pd.Series | np.ndarray,
    probabilities: dict[str, pd.Series | np.ndarray],
    n_bins: int = 10,
) -> pd.DataFrame:
    """Return equal-count calibration bins for one or more models."""
    truth = np.asarray(y_true, dtype=int)
    tables: list[pd.DataFrame] = []
    for model_name, values in probabilities.items():
        scores = np.asarray(values, dtype=float)
        frame = pd.DataFrame({"truth": truth, "probability": scores})
        unique_bins = min(n_bins, frame["probability"].nunique())
        if unique_bins < 2:
            frame["calibration_bin"] = 1
        else:
            frame["calibration_bin"] = (
                pd.qcut(frame["probability"].rank(method="first"), unique_bins, labels=False)
                .astype(int)
                .add(1)
            )
        grouped = (
            frame.groupby("calibration_bin", observed=True)
            .agg(
                count=("truth", "size"),
                mean_predicted=("probability", "mean"),
                observed_rate=("truth", "mean"),
            )
            .reset_index()
        )
        grouped.insert(0, "model", model_name)
        tables.append(grouped)
    return pd.concat(tables, ignore_index=True)


def model_comparison(predictions: dict[str, pd.DataFrame], split: str) -> pd.DataFrame:
    """Compare scorecard, boosting, and naive baseline under identical records."""
    partition = predictions[split]
    truth = partition["outcome_12m"]
    rows = []
    for model_name, column in (
        ("Logistic scorecard", "logistic_probability"),
        ("Gradient boosting", "boosting_probability"),
        ("Naive baseline", "baseline_probability"),
    ):
        rows.append({"model": model_name, "split": split, **probability_metrics(truth, partition[column])})
    return pd.DataFrame(rows)


def calibration_stress_check(
    y_true: pd.Series | np.ndarray,
    probability: pd.Series | np.ndarray,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Illustrate failure when a new environment creates unexpected defaults.

    Existing defaults remain defaults. Current non-defaults receive an added
    stress probability that is larger where the model expected safety. Scores
    stay frozen, so the resulting degradation is attributable to the shift.
    This is a separate fictional stress scenario, not an observed test result.
    """
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probability, dtype=float)
    rng = np.random.default_rng(seed + 9_973)
    extra_risk = 0.08 + 0.22 * (1 - scores)
    stressed = truth.copy()
    eligible = truth == 0
    stressed[eligible] = rng.binomial(1, extra_risk[eligible])
    comparison = pd.DataFrame(
        [
            {"scenario": "Observed test outcomes", **probability_metrics(truth, scores)},
            {"scenario": "Fictional stress-shift outcomes", **probability_metrics(stressed, scores)},
        ]
    )
    return comparison, stressed
