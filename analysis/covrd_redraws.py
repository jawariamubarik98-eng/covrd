"""Stability in COVRD: the folds are redrawn 200 times and every estimator is refitted.

Fig. 3(a). Takes about a minute on two processor cores.
"""

from multiprocessing import Pool

import numpy as np

from cybersickness import data as datasets
from cybersickness import estimators as est
from cybersickness.config import COVRD_DATA
from cybersickness.evaluation import bootstrap_gain, mae
from cybersickness.output import save_table, save_text_values

REDRAWS = 200
COLUMNS = ["redraw", "MAE_phase_median", "MAE_physiological", "MAE_reliability_aware"]
COLUMNS += ["MAE_self_report", "MAE_self_report_gated_physiology"]
COLUMNS += ["self_report_gain", "gain_ci_low", "gain_ci_high"]

PHASES = datasets.load_covrd_phases()


def one_redraw(seed):
    folds = datasets.random_folds(PHASES.participant.unique(), seed)
    y, features = PHASES.score.to_numpy(), datasets.SIX_FEATURES
    context, physio, gated, _ = est.correct_with_physiology(
        PHASES, folds, est.phase_median, features
    )
    answer, _, answer_gated, _ = est.correct_with_physiology(
        PHASES, folds, est.self_report, features
    )
    gain = bootstrap_gain(context, answer, y, PHASES.participant, n=1000, seed=seed)
    errors = [mae(p, y) for p in (context, physio, gated, answer, answer_gated)]
    return (seed, *errors, *gain)


def main():
    with Pool() as pool:
        rows = pool.map(one_redraw, range(REDRAWS))
    redraws = save_table(COVRD_DATA, "redraws_200.csv", rows, COLUMNS)

    section, values = "Results C. Redraws", []
    raw = dict(zip(COLUMNS, np.array(rows).T))
    for label, before, after in (
        ("Self-report over phase median", "phase_median", "self_report"),
        ("Physiological over phase median", "phase_median", "physiological"),
        ("Reliability-aware over phase median", "phase_median", "reliability_aware"),
        ("Reliability-aware over physiological", "physiological", "reliability_aware"),
    ):
        gain = raw[f"MAE_{before}"] - raw[f"MAE_{after}"]
        spread = (gain.mean(), gain.min(), gain.max())
        values += [
            (section, f"{label}, mean gain (range in ci columns)", *spread, REDRAWS, "points"),
            (
                section,
                f"{label}, share of redraws with a gain",
                100 * (gain > 0).mean(),
                None,
                None,
                REDRAWS,
                "%",
            ),
        ]
    above_zero = 100 * (redraws.gain_ci_low > 0).mean()
    values.append(
        (section, "Self-report interval excludes zero", above_zero, None, None, REDRAWS, "%")
    )
    save_text_values(values)


if __name__ == "__main__":
    main()
