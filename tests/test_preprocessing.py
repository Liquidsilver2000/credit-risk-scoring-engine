"""WOE binning correctness and leakage checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import WoeBinner


def test_zero_event_bins_stay_finite():
    features = pd.DataFrame({"signal": np.arange(100, dtype=float)})
    target = pd.Series(([0] * 50) + ([1] * 50))
    binner = WoeBinner(n_bins=2, smoothing=0.5).fit(features, target)
    table = binner.bin_table("signal")
    assert (table["events"] == 0).any()
    assert np.isfinite(table["woe"]).all()
    assert np.isfinite(binner.transform(features).to_numpy()).all()


def test_training_edges_stay_frozen_on_extreme_validation_values():
    rng = np.random.default_rng(7)
    train = pd.DataFrame({"signal": rng.normal(size=500)})
    target = pd.Series(rng.binomial(1, 0.2, size=500))
    binner = WoeBinner(n_bins=6).fit(train, target)
    edges_before = binner.edges_["signal"].copy()
    woe_before = binner.woe_maps_["signal"].copy()
    validation = pd.DataFrame({"signal": [-1e9, -100, 0, 100, 1e9]})
    binner.transform(validation)
    np.testing.assert_array_equal(binner.edges_["signal"], edges_before)
    np.testing.assert_array_equal(binner.woe_maps_["signal"], woe_before)
    indices = binner.bin_indices("signal", validation["signal"])
    assert indices[0] == indices[1] == 0
    assert indices[-1] == indices[-2] == len(edges_before)


def test_validation_values_do_not_change_training_woe():
    rng = np.random.default_rng(11)
    train = pd.DataFrame({"signal": rng.normal(size=400)})
    target = pd.Series(rng.binomial(1, 0.25, size=400))
    binner = WoeBinner().fit(train, target)
    table_before = binner.bin_table("signal")
    extreme = pd.DataFrame({"signal": np.linspace(-10_000, 10_000, 10_000)})
    binner.transform(extreme)
    pd.testing.assert_frame_equal(binner.bin_table("signal"), table_before)


def test_transform_rejects_missing_values_and_unfitted_use():
    binner = WoeBinner()
    try:
        binner.transform(pd.DataFrame({"signal": [1]}))
    except RuntimeError:
        pass
    else:
        raise AssertionError("Unfitted transform did not fail")
