"""Feature models with one person (or one fold of people) left out at a time.

Used where a richer set of predictors competes with, or is added to, an earlier answer: personal
traits, the detailed set of 104 physiological features, and the VRWalking sensors.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED
from .estimators import median_regression, with_intercept


def ridge():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RidgeCV(alphas=(0.1, 1, 10, 100, 1000)),
    )


def forest():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED),
    )


def one_person_folds(n):
    return [np.array([i]) for i in range(n)]


def _held_out(n, folds, fit_predict):
    predicted = np.zeros(n)
    for test in folds:
        train = np.ones(n, bool)
        train[test] = False
        predicted[test] = fit_predict(train, test)
    return predicted


def from_median(y, folds):
    return _held_out(len(y), folds, lambda train, test: np.median(y[train]))


def from_answer(answer, y, folds):
    """Median-regression line from an earlier answer."""
    design = with_intercept(answer)

    def fit_predict(train, test):
        return design[test] @ median_regression(design[train], y[train])

    return np.clip(_held_out(len(y), folds, fit_predict), 0, None)


def from_features(features, y, folds, model):
    def fit_predict(train, test):
        return model().fit(features[train], y[train]).predict(features[test])

    return np.clip(_held_out(len(y), folds, fit_predict), 0, None)


def from_answer_and_features(features, answer, y, folds, model):
    """The line from the earlier answer, then a feature model of what the line missed."""
    design = with_intercept(answer)

    def fit_predict(train, test):
        rows = np.where(train)[0]
        part = np.random.default_rng(SEED).permutation(len(rows)) % 5
        missed = np.zeros(len(rows))  # cross-fitted errors of the line
        for k in range(5):
            fit, held = rows[part != k], rows[part == k]
            missed[part == k] = y[held] - design[held] @ median_regression(design[fit], y[fit])
        line = median_regression(design[train], y[train])
        return design[test] @ line + model().fit(features[rows], missed).predict(features[test])

    return np.clip(_held_out(len(y), folds, fit_predict), 0, None)
