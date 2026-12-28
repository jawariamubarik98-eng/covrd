"""The estimators compared in the paper.

A "base" estimator is a function ``base(train, test) -> predictions for test``. The physiological
and reliability-aware estimators take a base estimator and correct it with sensor features.
"""

import numpy as np
from scipy.optimize import linprog

from .config import RIDGE_PENALTY, SCORE_MAX


# ---------------------------------------------------------------- median regression
def with_intercept(*columns):
    columns = [np.asarray(column, float) for column in columns]
    return np.column_stack([np.ones(len(columns[0]))] + columns)


def median_regression(design, y):
    """Coefficients that minimise the sum of absolute errors, found by linear programming."""
    n, p = design.shape
    cost = np.r_[np.zeros(2 * p), np.ones(2 * n)]
    equality = np.hstack([design, -design, np.eye(n), -np.eye(n)])
    solution = linprog(cost, A_eq=equality, b_eq=y, bounds=(0, None), method="highs").x
    return solution[:p] - solution[p : 2 * p]


def leave_one_out_line(design, y, upper=SCORE_MAX):
    """Median-regression line fitted without each person in turn.

    Returns the prediction for the person left out and the median of everybody else.
    """
    n = len(y)
    predicted, median = np.zeros(n), np.zeros(n)
    for i in range(n):
        others = np.arange(n) != i
        coefficients = median_regression(design[others], y[others])
        predicted[i] = np.clip(design[i] @ coefficients, 0, upper)
        median[i] = np.median(y[others])
    return predicted, median


# ---------------------------------------------------------------- base estimators
def training_median(train, test):
    return np.full(len(test), np.median(train.score))


def phase_median(train, test):
    return test.phase.map(train.groupby("phase").score.median()).to_numpy(float)


def phase_mean(train, test):
    return test.phase.map(train.groupby("phase").score.mean()).to_numpy(float)


def previous_score(train, test):
    """The person's own score from the phase before. Phase 1 has none, so its median is used."""
    return np.where(test.phase == 1, phase_median(train, test), test.previous.fillna(0))


def self_report(train, test):
    """One median-regression line per phase, from the score of the phase before."""
    predicted = np.zeros(len(test))
    for phase in test.phase.unique():
        rows = (test.phase == phase).to_numpy()
        same_phase = train[train.phase == phase]
        if phase == 1:
            predicted[rows] = same_phase.score.median()
            continue
        line = median_regression(with_intercept(same_phase.previous), same_phase.score.to_numpy())
        predicted[rows] = np.clip(with_intercept(test.previous[rows]) @ line, 0, SCORE_MAX)
    return predicted


def out_of_fold(data, folds, base):
    """Predictions for every row from a model that never saw that row's participant."""
    predicted = np.full(len(data), np.nan)
    for fold in folds:
        test = data.participant.isin(fold["test"]).to_numpy()
        predicted[test] = base(_subset(data, ~test), _subset(data, test))
    return predicted


# ---------------------------------------------------------------- physiology and the gate
def _subset(data, rows):
    return data[rows].reset_index(drop=True)


def _weighted_ridge(X, y, people, penalty=RIDGE_PENALTY):
    """Ridge regression in which every participant has the same total weight."""
    weight = 1 / (people.nunique() * people.groupby(people).transform("size").to_numpy())
    design = with_intercept(*X.T)
    shrink = penalty * np.eye(design.shape[1])
    shrink[0, 0] = 0  # the intercept is not penalised
    return np.linalg.solve(design.T @ (weight[:, None] * design) + shrink, design.T @ (weight * y))


def _correct(train, test, base, features):
    """Add to the base estimate the departure that the features predict."""
    scale = max(1, np.subtract(*np.percentile(train.score, [75, 25])))
    residual = (train.score.to_numpy() - base(train, train)) / scale

    usable = train[features].notna().all(axis=1).to_numpy()
    mean = train.loc[usable, features].mean().to_numpy()
    sd = train.loc[usable, features].std(ddof=0).to_numpy()
    coefficients = _weighted_ridge(
        (train.loc[usable, features].to_numpy() - mean) / sd,
        residual[usable],
        train.loc[usable, "participant"],
    )

    valid = test[features].notna().all(axis=1).to_numpy()
    standardized = (test[features].to_numpy() - mean) / sd
    departure = np.zeros(len(test))
    departure[valid] = coefficients[0] + standardized[valid] @ coefficients[1:]

    reference = base(train, test)
    corrected = np.clip(reference + scale * departure, 0, SCORE_MAX)
    # What is known before the outcome: the reference, the correction, its size, and how far the
    # features lie from the training mean. The gate predicts from these whether to correct.
    indicators = np.column_stack(
        [
            (reference - np.median(train.score)) / scale,
            (corrected - reference) / scale,
            np.abs(corrected - reference) / scale,
            np.sqrt((standardized**2).mean(axis=1)),
        ]
    )
    return reference, corrected, valid, indicators, scale


def correct_with_physiology(data, folds, base, features):
    """Out-of-fold predictions of the base, the corrected and the gated estimator.

    The corrected estimator always applies the physiological correction. The gated
    (reliability-aware) estimator applies it only where a second model, trained on cross-fitted
    predictions inside the training set, expects it to reduce the error.

    Returns ``base, corrected, gated, used``.
    """
    n = len(data)
    base_pred, always, gated = np.zeros(n), np.zeros(n), np.zeros(n)
    used = np.zeros(n, bool)
    for fold in folds:
        test_rows = data.participant.isin(fold["test"]).to_numpy()
        train, test = _subset(data, ~test_rows), _subset(data, test_rows)

        # cross-fitted: how much would the correction have helped each training row?
        indicators = np.full((len(train), 4), np.nan)
        benefit = np.full(len(train), np.nan)
        for inner in fold["inner"]:
            held_out = train.participant.isin(inner["validation"]).to_numpy()
            fit, validation = _subset(train, ~held_out), _subset(train, held_out)
            reference, corrected, _, z, scale = _correct(fit, validation, base, features)
            y = validation.score.to_numpy()
            indicators[held_out] = z
            benefit[held_out] = (np.abs(y - reference) - np.abs(y - corrected)) / scale

        known = np.isfinite(indicators).all(axis=1)
        mean, sd = indicators[known].mean(axis=0), indicators[known].std(axis=0)
        sd[sd == 0] = 1
        gate = _weighted_ridge(
            (indicators[known] - mean) / sd,
            benefit[known],
            train.participant[known].reset_index(drop=True),
        )

        reference, corrected, valid, z, _ = _correct(train, test, base, features)
        expected = np.full(len(test), -1.0)
        expected[valid] = gate[0] + ((z[valid] - mean) / sd) @ gate[1:]
        apply = valid & (expected > 0)

        base_pred[test_rows] = reference
        always[test_rows] = np.where(valid, corrected, reference)
        gated[test_rows] = np.where(apply, corrected, reference)
        used[test_rows] = apply
    return base_pred, always, gated, used
