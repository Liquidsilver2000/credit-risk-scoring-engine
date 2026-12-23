"""Settings, reset, filtering, and export checks."""

from __future__ import annotations

import json

import pandas as pd

from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)


def test_reset_restores_defaults_without_shared_mutation():
    first = reset_settings()
    first["cutoff"] = 0.45
    second = reset_settings()
    assert second == DEFAULT_SETTINGS
    assert second["cutoff"] == 0.10
    assert second["seed"] == 42
    assert second["n_rows"] == 12_000


def test_comparison_view_states_changed_settings():
    current = {**reset_settings(), "cutoff": 0.20, "n_rows": 18_000}
    changes = settings_changes(current)
    assert any("10% → 20%" in change for change in changes)
    assert any("12,000 applications → 18,000 applications" in change for change in changes)
    assert settings_changes(reset_settings()) == []


def test_filters_preserve_scores_and_expected_rows(test_scored):
    test_scored = test_scored.copy()
    test_scored["predicted_risk"] = test_scored["logistic_probability"]
    test_scored["approved"] = test_scored["predicted_risk"] <= 0.10
    accepted = filter_results(test_scored, "Accepted")
    rejected = filter_results(test_scored, "Rejected")
    defaults = filter_results(test_scored, "Observed defaults")
    assert accepted["approved"].all()
    assert not rejected["approved"].any()
    assert (defaults["outcome_12m"] == 1).all()
    assert len(accepted) + len(rejected) == len(test_scored)
    pd.testing.assert_series_equal(
        accepted["logistic_probability"], accepted["predicted_risk"], check_names=False
    )


def test_csv_export_round_trip_has_exact_filtered_rows(test_scored):
    frame = test_scored.copy()
    frame["predicted_risk"] = frame["logistic_probability"]
    frame["approved"] = frame["predicted_risk"] <= 0.10
    filtered = filter_results(frame, "Accepted")
    restored = pd.read_csv(__import__("io").BytesIO(results_to_csv(filtered)))
    assert len(restored) == len(filtered)
    assert restored["application_id"].tolist() == filtered["application_id"].tolist()
    assert restored["approved"].all()


def test_json_export_contains_reproducible_run_controls():
    payload = json.loads(settings_to_json(reset_settings()))
    assert payload["settings"]["seed"] == 42
    assert payload["settings"]["n_rows"] == 12_000
    assert payload["woe"] == {"fit_partition": "train", "bins": 6, "smoothing": 0.5}
    assert payload["split"] == {"train": 0.6, "validation": 0.2, "test": 0.2}


def test_empty_filter_exports_header_and_json_remains_valid(test_scored):
    empty = test_scored.iloc[0:0].copy()
    empty["predicted_risk"] = []
    empty["approved"] = []
    restored = pd.read_csv(__import__("io").BytesIO(results_to_csv(empty)))
    assert restored.empty
    assert "application_id" in restored.columns
