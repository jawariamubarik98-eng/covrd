"""The published COVRD values, recomputed from the files in this repository (a few seconds).

python -m pytest
"""

import numpy as np
import pytest

from analysis.covrd_timing import choose_cutoff
from cybersickness import data as datasets
from cybersickness import estimators as est
from cybersickness.evaluation import auc, bootstrap_gain, error_measures, mae


@pytest.fixture(scope="module")
def covrd():
    phases, folds = datasets.load_covrd_phases(), datasets.load_covrd_folds()
    return phases, folds, phases.score.to_numpy()


def test_median_regression_finds_the_exact_line_despite_an_outlier():
    x = np.arange(9.0)
    y = 2 + 3 * x
    y[4] = 100
    assert est.median_regression(est.with_intercept(x), y) == pytest.approx([2, 3])


def test_auc_counts_ties_as_half():
    positive = np.array([False, False, True, True])
    assert auc(np.array([1, 2, 2, 3]), positive) == 0.875


def test_no_person_is_in_both_training_and_test(covrd):
    phases, folds, _ = covrd
    tested = [person for fold in folds for person in fold["test"]]
    assert sorted(tested) == sorted(phases.participant.unique())
    for fold in folds:
        inner = {person for part in fold["inner"] for person in part["validation"]}
        assert not inner & set(fold["test"])


def test_cohort(covrd):
    phases, _, _ = covrd
    assert (len(phases), phases.participant.nunique()) == (204, 53)


@pytest.mark.parametrize(
    "base, expected",
    [
        (est.training_median, (15.82, 25.48, -0.15)),
        (est.phase_median, (14.45, 22.37, 0.11)),
        (est.previous_score, (10.12, 16.02, 0.54)),
        (est.self_report, (8.84, 13.50, 0.68)),
    ],
)
def test_table_3_without_physiology(covrd, base, expected):
    phases, folds, y = covrd
    measures = error_measures(est.out_of_fold(phases, folds, base), y)
    assert [measures[k] for k in ("MAE", "RMSE", "R2")] == pytest.approx(expected, abs=0.0051)


@pytest.mark.parametrize(
    "base, always, gated", [(est.phase_median, 17.17, 14.33), (est.self_report, 9.70, 8.81)]
)
def test_table_3_with_physiology(covrd, base, always, gated):
    phases, folds, y = covrd
    result = est.correct_with_physiology(phases, folds, base, datasets.SIX_FEATURES)
    assert mae(result[1], y) == pytest.approx(always, abs=0.0051)
    assert mae(result[2], y) == pytest.approx(gated, abs=0.0051)


def test_main_gain_and_its_interval(covrd):
    phases, folds, y = covrd
    context = est.out_of_fold(phases, folds, est.phase_median)
    answer = est.out_of_fold(phases, folds, est.self_report)
    gain = bootstrap_gain(context, answer, y, phases.participant)
    assert gain == pytest.approx((5.61, 3.50, 7.83), abs=0.0051)


def test_early_warning_after_phase_2():
    score = datasets.load_covrd_scores().sickness
    x, final = score[2].to_numpy(float), score[4].to_numpy(float)
    sick, people = final >= np.quantile(final, 0.75), np.arange(60)
    cutoffs = [choose_cutoff(x[people != i], sick[people != i], "youden") for i in people]
    alert = x >= np.array(cutoffs)
    assert (sick.sum(), (alert & sick).sum(), (~alert & ~sick).sum()) == (15, 13, 35)
