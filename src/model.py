"""Fit scorecard and comparison models and explain individual decisions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from data.generate_data import FEATURE_COLUMNS
from src.preprocessing import WoeBinner

PROBABILITY_COLUMNS = {
    "Logistic scorecard": "logistic_probability",
    "Gradient boosting": "boosting_probability",
    "Naive baseline": "baseline_probability",
}


@dataclass
class ModelArtifacts:
    """Fitted transformers/models and fixed out-of-partition predictions."""

    binner: WoeBinner
    logistic: LogisticRegression
    boosting: HistGradientBoostingClassifier
    predictions: dict[str, pd.DataFrame]
    train_event_rate: float


def train_models(applications: pd.DataFrame, seed: int = 42) -> ModelArtifacts:
    """Train on train only; predict every partition once for later decisions."""
    if "split" not in applications:
        raise ValueError("applications must include a split column")
    train = applications.loc[applications["split"] == "train"]
    if train.empty:
        raise ValueError("training partition is empty")

    x_train = train[FEATURE_COLUMNS]
    y_train = train["outcome_12m"].astype(int)
    binner = WoeBinner(n_bins=6, smoothing=0.5)
    train_woe = binner.fit(x_train, y_train).transform(x_train)
    logistic = LogisticRegression(max_iter=2_000, solver="lbfgs", random_state=seed)
    logistic.fit(train_woe, y_train)

    boosting = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=180,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
    )
    boosting.fit(x_train, y_train)
    train_event_rate = float(y_train.mean())

    predictions: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "validation", "test"):
        partition = applications.loc[applications["split"] == split_name]
        features = partition[FEATURE_COLUMNS]
        transformed = binner.transform(features)
        predictions[split_name] = pd.DataFrame(
            {
                "application_id": partition["application_id"].to_numpy(),
                "outcome_12m": partition["outcome_12m"].to_numpy(dtype=int),
                "logistic_probability": logistic.predict_proba(transformed)[:, 1],
                "boosting_probability": boosting.predict_proba(features)[:, 1],
                "baseline_probability": np.full(len(partition), train_event_rate),
            },
            index=partition.index,
        )
    return ModelArtifacts(
        binner=binner,
        logistic=logistic,
        boosting=boosting,
        predictions=predictions,
        train_event_rate=train_event_rate,
    )


def combine_predictions(applications: pd.DataFrame, artifacts: ModelArtifacts) -> pd.DataFrame:
    """Join all fixed predictions to source features exactly once per application."""
    scores = pd.concat(artifacts.predictions.values()).drop(columns="outcome_12m")
    return applications.merge(scores, on="application_id", how="left", validate="one_to_one")


def score_contributions(applicant: pd.Series, artifacts: ModelArtifacts) -> tuple[pd.DataFrame, float, float]:
    """Decompose one scorecard decision on the additive log-odds scale."""
    features = applicant[FEATURE_COLUMNS].to_frame().T
    transformed = artifacts.binner.transform(features).iloc[0]
    coefficients = artifacts.logistic.coef_[0]
    rows: list[dict[str, float | str]] = []
    for index, feature in enumerate(FEATURE_COLUMNS):
        woe_column = f"{feature}__woe"
        coefficient = float(coefficients[index])
        woe = float(transformed[woe_column])
        rows.append(
            {
                "feature": feature,
                "applicant_value": float(applicant[feature]),
                "woe": woe,
                "coefficient": coefficient,
                "contribution": coefficient * woe,
            }
        )
    contributions = pd.DataFrame(rows)
    intercept = float(artifacts.logistic.intercept_[0])
    log_odds = intercept + float(contributions["contribution"].sum())
    probability = float(1 / (1 + np.exp(-log_odds)))
    return contributions, intercept, probability
