"""Shared small-run fixtures keep the correctness suite fast and deterministic."""

from __future__ import annotations

import pytest

from data.generate_data import generate_applications
from src.model import combine_predictions, train_models


@pytest.fixture(scope="session")
def applications():
    return generate_applications(seed=42, n_rows=2_000)


@pytest.fixture(scope="session")
def artifacts(applications):
    return train_models(applications, seed=42)


@pytest.fixture(scope="session")
def scored(applications, artifacts):
    return combine_predictions(applications, artifacts)


@pytest.fixture(scope="session")
def test_scored(scored):
    return scored.loc[scored["split"] == "test"].copy()
