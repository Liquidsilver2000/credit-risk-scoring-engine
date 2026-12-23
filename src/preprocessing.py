"""Train-only quantile binning with smoothed weight of evidence (WOE)."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd


class WoeBinner:
    """Fit frozen training edges and map numeric features to smoothed WOE.

    A separate Laplace-style smoothing term keeps bins with zero events (or
    zero non-events) finite. No validation or test values influence the edges
    or WOE estimates.
    """

    def __init__(self, n_bins: int = 6, smoothing: float = 0.5) -> None:
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.edges_: dict[str, np.ndarray] = {}
        self.woe_maps_: dict[str, np.ndarray] = {}
        self.bin_tables_: dict[str, pd.DataFrame] = {}
        self.is_fitted_ = False

    def fit(self, features: pd.DataFrame, target: pd.Series | np.ndarray) -> Self:
        """Learn edges and WOE values from the training partition only."""
        y = np.asarray(target, dtype=int)
        if len(features) != len(y):
            raise ValueError("features and target must have equal length")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("target must be binary")
        if len(np.unique(y)) < 2:
            raise ValueError("training target must contain both classes")

        self.edges_ = {}
        self.woe_maps_ = {}
        self.bin_tables_ = {}
        total_events = float(y.sum())
        total_non_events = float(len(y) - total_events)

        for feature in features.columns:
            values = pd.to_numeric(features[feature], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{feature} contains missing or infinite values")
            quantiles = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            edges = np.unique(np.quantile(values, quantiles))
            # Exact maximum interior edges would otherwise create an empty last bin.
            edges = edges[edges < values.max()]
            bin_index = np.searchsorted(edges, values, side="right")
            n_observed_bins = len(edges) + 1
            events = np.bincount(bin_index, weights=y, minlength=n_observed_bins)
            counts = np.bincount(bin_index, minlength=n_observed_bins).astype(float)
            non_events = counts - events
            smoothed_event_share = (events + self.smoothing) / (
                total_events + self.smoothing * n_observed_bins
            )
            smoothed_non_event_share = (non_events + self.smoothing) / (
                total_non_events + self.smoothing * n_observed_bins
            )
            woe = np.log(smoothed_non_event_share / smoothed_event_share)
            self.edges_[feature] = edges
            self.woe_maps_[feature] = woe
            self.bin_tables_[feature] = self._make_bin_table(feature, edges, counts, events, non_events, woe)

        self.is_fitted_ = True
        return self

    @staticmethod
    def _make_bin_table(
        feature: str,
        edges: np.ndarray,
        counts: np.ndarray,
        events: np.ndarray,
        non_events: np.ndarray,
        woe: np.ndarray,
    ) -> pd.DataFrame:
        lower = np.concatenate(([-np.inf], edges))
        upper = np.concatenate((edges, [np.inf]))
        return pd.DataFrame(
            {
                "feature": feature,
                "bin": np.arange(len(counts)),
                "lower": lower,
                "upper": upper,
                "count": counts.astype(int),
                "events": events.astype(int),
                "non_events": non_events.astype(int),
                "woe": woe,
            }
        )

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """Transform values using the exact edges and WOE maps learned in fit."""
        if not self.is_fitted_:
            raise RuntimeError("WoeBinner must be fitted before transform")
        missing = set(self.edges_).difference(features.columns)
        if missing:
            raise ValueError(f"Missing fitted features: {sorted(missing)}")
        transformed: dict[str, np.ndarray] = {}
        for feature, edges in self.edges_.items():
            values = pd.to_numeric(features[feature], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{feature} contains missing or infinite values")
            indices = np.searchsorted(edges, values, side="right")
            transformed[f"{feature}__woe"] = self.woe_maps_[feature][indices]
        return pd.DataFrame(transformed, index=features.index)

    def bin_indices(self, feature: str, values: pd.Series | np.ndarray) -> np.ndarray:
        """Return bin numbers for inspection without altering fitted edges."""
        if feature not in self.edges_:
            raise KeyError(f"Unknown or unfitted feature: {feature}")
        numeric = np.asarray(values, dtype=float)
        return np.searchsorted(self.edges_[feature], numeric, side="right")

    def bin_table(self, feature: str) -> pd.DataFrame:
        """Return a defensive copy of a feature's training bin statistics."""
        if feature not in self.bin_tables_:
            raise KeyError(f"Unknown or unfitted feature: {feature}")
        return self.bin_tables_[feature].copy()
