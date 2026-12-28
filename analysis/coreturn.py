"""CoReTurn: does the answer from one session carry over to another day?

Needs data/coreturn/sessions.csv, which coreturn_prepare.py makes from the released file.
"""

import numpy as np
import pandas as pd
from scipy import stats

from cybersickness.config import CORETURN_RESULTS, DATA, RIDGE_PENALTY, SICKEST_QUANTILE
from cybersickness.data import require
from cybersickness.estimators import leave_one_out_line, median_regression, with_intercept
from cybersickness.evaluation import auc, bootstrap_gain, bootstrap_statistic, mae
from cybersickness.output import save_table

BOOTSTRAP_SEED = 20261110
SIGNALS = ["heart_rate", "skin_conductance", "skin_conductance_sd", "skin_temperature"]


def add_signals(answer, change, y):
    """The line from the earlier answer, corrected by a ridge model of the change in signals."""
    n, design, predicted = len(y), with_intercept(answer), np.zeros(len(y))
    for i in range(n):
        train = np.arange(n) != i
        base = design @ median_regression(design[train], y[train])
        mean, sd = change[train].mean(axis=0), change[train].std(axis=0)
        Z = with_intercept(*((change - mean) / sd).T)
        shrink = RIDGE_PENALTY * np.eye(Z.shape[1])
        shrink[0, 0] = 0
        left = Z[train].T @ Z[train] / train.sum() + shrink
        right = Z[train].T @ (y[train] - base[train]) / train.sum()
        predicted[i] = base[i] + Z[i] @ np.linalg.solve(left, right)
    return np.clip(predicted, 0, None)


def main():
    sessions = pd.read_csv(require(DATA / "coreturn" / "sessions.csv"))
    wide = sessions[sessions.session <= 3].pivot(index="participant", columns="session")
    answers, signals = [], []
    for target, earlier in ((2, [1]), (3, [1, 2])):
        complete = wide[wide.ssq[[1, 2, target]].notna().all(axis=1)]
        y, people = complete.ssq[target].to_numpy(), np.arange(len(complete))
        sick = y >= np.quantile(y, SICKEST_QUANTILE)

        for session in earlier:
            x = complete.ssq[session].to_numpy()
            answer, median = leave_one_out_line(with_intercept(x), y, upper=None)
            draw = dict(n_people=len(y), seed=BOOTSTRAP_SEED)
            answers.append(
                (target, session, len(y), mae(median, y), mae(answer, y))
                + bootstrap_gain(median, answer, y, people, percent=True, seed=BOOTSTRAP_SEED)
                + (auc(x, sick), *bootstrap_statistic(lambda i: auc(x[i], sick[i]), **draw))
                + (stats.spearmanr(x, y)[0],)
                + bootstrap_statistic(lambda i: stats.spearmanr(x[i], y[i])[0], **draw)
            )

        # signals are added to the most recent answer
        change = np.column_stack(
            [(complete[s][target] - complete[s][1]).to_numpy(float) for s in SIGNALS]
        )
        both = add_signals(x, change, y)
        gain = bootstrap_gain(answer, both, y, people, seed=BOOTSTRAP_SEED)
        signals.append((target, session, len(y), mae(answer, y), mae(both, y), *gain))

    columns = ["session_predicted", "session_asked", "n", "MAE_median", "MAE_answer"]
    columns += ["error_reduction_pct", "pct_ci_low", "pct_ci_high"]
    columns += ["AUC_sickest_quarter", "AUC_ci_low", "AUC_ci_high"]
    columns += ["spearman", "spearman_ci_low", "spearman_ci_high"]
    save_table(CORETURN_RESULTS, "answer_from_an_earlier_session.csv", answers, columns)
    columns = ["session_predicted", "session_asked", "n", "MAE_answer", "MAE_answer_and_signals"]
    columns += ["gain", "ci_low", "ci_high"]
    save_table(CORETURN_RESULTS, "wearable_signals_added.csv", signals, columns)


if __name__ == "__main__":
    main()
