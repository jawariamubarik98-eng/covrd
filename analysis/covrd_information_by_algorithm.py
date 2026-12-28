"""Four sets of information crossed with five learning algorithms (COVRD, Phases 2-4).

Table 10 and Fig. 7: 20 repetitions of five-fold cross-validation over people. The last block
deliberately lets the same people appear in training and test.
"""

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from cybersickness import data as datasets
from cybersickness.config import COVRD_DATA, COVRD_TABLES, SCORE_MAX
from cybersickness.estimators import median_regression, with_intercept
from cybersickness.evaluation import variance_shares
from cybersickness.output import save_table, save_text_values

REPETITIONS = 20
SHARED = "Phase, physiology (people shared between training and test)"

PHASES = datasets.load_covrd_phases().query("phase > 1").reset_index(drop=True)
Y = PHASES.score.to_numpy()
_phase = np.column_stack([(PHASES.phase == k).astype(float) for k in (2, 3, 4)])
_answer = PHASES.previous.to_numpy()[:, None]
_physiology = PHASES[datasets.SIX_FEATURES].to_numpy()
INFORMATION = {
    "Phase": np.hstack([_phase]),
    "Phase, physiology": np.hstack([_phase, _physiology]),
    "Phase, answer": np.hstack([_phase, _answer, _phase * _answer]),
    "Phase, answer, physiology": np.hstack([_phase, _answer, _phase * _answer, _physiology]),
}


class MedianRegression:
    def fit(self, X, y):
        self.scaler = StandardScaler().fit(X)
        self.coefficients = median_regression(with_intercept(*self.scaler.transform(X).T), y)
        return self

    def predict(self, X):
        return with_intercept(*self.scaler.transform(X).T) @ self.coefficients


ALGORITHMS = {
    "median": MedianRegression,
    "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1, 10, 100))),
    "svr": lambda: make_pipeline(StandardScaler(), SVR(C=10)),
    "forest": lambda: RandomForestRegressor(300, min_samples_leaf=3, random_state=0),
    "boost": lambda: HistGradientBoostingRegressor(
        loss="absolute_error", min_samples_leaf=10, max_iter=100, random_state=0
    ),
}
COLUMN_NAMES = {
    "median": "median_regression",
    "ridge": "ridge",
    "svr": "support_vector",
    "forest": "random_forest",
    "boost": "gradient_boosting",
}


def one_repetition(seed):
    folds = datasets.random_folds(PHASES.participant.unique(), 1000 + seed)
    held_out = [PHASES.participant.isin(f["test"]).to_numpy() for f in folds]
    row_fold = np.random.default_rng(seed).permutation(len(Y)) % 5
    shared = [row_fold == k for k in range(5)]

    blocks = [(name, X, held_out) for name, X in INFORMATION.items()]
    blocks.append((SHARED, INFORMATION["Phase, physiology"], shared))
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, X, tests in blocks:
            for algorithm, model in ALGORITHMS.items():
                for k, test in enumerate(tests):
                    predicted = model().fit(X[~test], Y[~test]).predict(X[test])
                    error = np.abs(np.clip(predicted, 0, SCORE_MAX) - Y[test]).sum()
                    rows.append((seed, k, name, algorithm, error, test.sum()))
    return rows


def main():
    with Pool() as pool:
        rows = sum(pool.map(one_repetition, range(REPETITIONS)), [])
    columns = ["repetition", "fold", "information", "algorithm", "sum_absolute_error", "n"]
    raw = pd.DataFrame(rows, columns=columns)
    save_table(COVRD_DATA, "information_by_algorithm_all_folds.csv", raw)

    # every repetition covers the same 155 phases, so pooling folds and averaging agree
    total = raw.groupby(["information", "algorithm"])[["sum_absolute_error", "n"]].sum()
    error = (total.sum_absolute_error / total.n).unstack()
    error = error.loc[[*INFORMATION, SHARED], list(ALGORITHMS)].rename(columns=COLUMN_NAMES)
    save_table(COVRD_TABLES, "Table_10_information_by_algorithm.csv", error.reset_index())

    section = "Results I. Information and algorithm"
    shares = 100 * variance_shares(error.loc[list(INFORMATION)])
    values = [
        (
            section,
            f"Share of the variation in error explained by {name}",
            share,
            None,
            None,
            None,
            "%",
        )
        for name, share in zip(("information", "learning algorithm", "interaction"), shares)
    ]
    boosting, honest = error.gradient_boosting, error.loc["Phase, physiology"]
    optimism = honest - error.loc[SHARED]
    for label, value in (
        (
            "Boosting with physiology, error for new people minus phase-only boosting",
            boosting["Phase, physiology"] - boosting["Phase"],
        ),
        (
            "Boosting with physiology, phase-only error minus error when people are shared",
            boosting["Phase"] - boosting[SHARED],
        ),
        ("Apparent improvement from sharing people, smallest of five algorithms", optimism.min()),
        ("Apparent improvement from sharing people, largest of five algorithms", optimism.max()),
    ):
        values.append((section, label, value, None, None, len(Y), "points"))
    save_text_values(values)


if __name__ == "__main__":
    main()
