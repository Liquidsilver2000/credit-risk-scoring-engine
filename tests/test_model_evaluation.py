"""Model explanation, independent metrics, and cutoff invariants."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from src.evaluation import (
    calibration_stress_check,
    cutoff_curve,
    decision_metrics,
    model_comparison,
    probability_metrics,
)
from src.model import score_contributions


def test_score_contributions_reconstruct_log_odds_and_probability(test_scored, artifacts):
    applicant = test_scored.iloc[0]
    contributions, intercept, probability = score_contributions(applicant, artifacts)
    assert np.isclose(probability, applicant["logistic_probability"], atol=1e-12)
    log_odds = np.log(probability / (1 - probability))
    assert np.isclose(intercept + contributions["contribution"].sum(), log_odds, atol=1e-12)


def test_brier_and_auc_match_independent_calculations(test_scored):
    truth = test_scored["outcome_12m"].to_numpy()
    scores = test_scored["logistic_probability"].to_numpy()
    metrics = probability_metrics(truth, scores)
    expected_brier = np.mean((scores - truth) ** 2)
    positives = truth == 1
    n_positive = positives.sum()
    n_negative = (~positives).sum()
    expected_auc = (rankdata(scores)[positives].sum() - n_positive * (n_positive + 1) / 2) / (
        n_positive * n_negative
    )
    assert np.isclose(metrics["brier"], expected_brier)
    assert np.isclose(metrics["roc_auc"], expected_auc)


def test_naive_baseline_uses_same_records_and_training_rate(applications, artifacts):
    comparison = model_comparison(artifacts.predictions, "test")
    baseline = comparison.loc[comparison["model"] == "Naive baseline"].iloc[0]
    train_rate = applications.loc[applications["split"] == "train", "outcome_12m"].mean()
    assert baseline["count"] == (applications["split"] == "test").sum()
    assert np.isclose(baseline["mean_predicted_risk"], train_rate)
    assert baseline["roc_auc"] == 0.5


def test_raising_cutoff_never_reduces_approvals_on_fixed_scores(test_scored):
    truth = test_scored["outcome_12m"]
    scores = test_scored["logistic_probability"]
    accepted = [
        decision_metrics(truth, scores, cutoff)["accepted_count"] for cutoff in np.linspace(0, 1, 101)
    ]
    assert all(higher >= lower for lower, higher in zip(accepted, accepted[1:], strict=False))
    assert accepted[-1] == len(test_scored)


def test_empty_accepted_group_returns_nan_for_na_display():
    metrics = decision_metrics([0, 1, 0], [0.5, 0.8, 0.9], cutoff=0.1)
    assert metrics["accepted_count"] == 0
    assert np.isnan(metrics["accepted_bad_rate"])
    assert metrics["missed_defaults"] == 1


def test_curve_contains_guided_cutoffs_and_has_table_fields(test_scored):
    curve = cutoff_curve(
        test_scored["outcome_12m"], test_scored["logistic_probability"], extra_cutoffs=[0.10, 0.20]
    )
    assert {0.10, 0.20}.issubset(set(curve["cutoff"]))
    assert {"accepted_count", "accepted_bad_rate", "missed_default_rate"}.issubset(curve.columns)


def test_stress_check_exposes_calibration_failure(test_scored):
    comparison, stressed = calibration_stress_check(
        test_scored["outcome_12m"], test_scored["logistic_probability"], seed=42
    )
    assert len(stressed) == len(test_scored)
    assert comparison.iloc[1]["brier"] > comparison.iloc[0]["brier"]
    assert comparison.iloc[1]["observed_default_rate"] > comparison.iloc[0]["observed_default_rate"]


def test_all_partitions_receive_finite_fixed_predictions(artifacts):
    for partition in artifacts.predictions.values():
        columns = ["logistic_probability", "boosting_probability", "baseline_probability"]
        assert np.isfinite(partition[columns].to_numpy()).all()
        assert partition[columns].apply(lambda values: values.between(0, 1)).all().all()
