"""Synthetic data reproducibility, schema, and partition checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.generate_data import FEATURE_COLUMNS, REQUIRED_COLUMNS, generate_applications


def test_generation_is_reproducible():
    first = generate_applications(seed=42, n_rows=1_000)
    second = generate_applications(seed=42, n_rows=1_000)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_changes_sample_but_not_schema():
    first = generate_applications(seed=42, n_rows=1_000)
    second = generate_applications(seed=43, n_rows=1_000)
    assert first.columns.equals(second.columns)
    assert not first[FEATURE_COLUMNS].equals(second[FEATURE_COLUMNS])


def test_schema_ranges_and_one_row_per_household(applications):
    assert list(applications.columns) == REQUIRED_COLUMNS
    assert applications["application_id"].is_unique
    assert applications["household_id"].is_unique
    assert not applications.isna().any().any()
    assert set(applications["outcome_12m"].unique()) == {0, 1}
    assert applications["annual_income"].between(18_000, 250_000).all()
    assert applications["credit_utilization"].between(0.01, 1.25).all()
    assert applications["on_time_payment_rate"].between(0.55, 1.0).all()
    assert applications["history_length_months"].between(1, 360).all()
    assert applications["debt_to_income"].between(0.02, 1.20).all()


def test_partitions_are_disjoint_complete_and_sixty_twenty_twenty(applications):
    assert len(applications) == 2_000
    counts = applications.groupby("split", observed=True).size()
    assert counts.to_dict() == {"train": 1_200, "validation": 400, "test": 400}
    assert set(applications["split"].astype(str)) == {"train", "validation", "test"}
    assert np.isclose(
        applications.loc[applications["split"] == "train", "outcome_12m"].mean(),
        applications["outcome_12m"].mean(),
        atol=0.03,
    )


def test_simulator_truth_is_not_leaked_as_a_predictor(applications):
    forbidden = [column for column in applications if "probability" in column or "latent" in column]
    assert forbidden == []
    assert set(FEATURE_COLUMNS).isdisjoint({"outcome_12m", "split", "application_id", "household_id"})


def test_bounded_generation_rejects_invalid_inputs():
    for seed, rows in ((0, 1_000), (42, 100), (42, 100_001)):
        try:
            generate_applications(seed=seed, n_rows=rows)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted invalid seed/rows: {seed}/{rows}")
