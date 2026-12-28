"""Error measures, rankings and participant-level intervals."""

import numpy as np

from .config import N_BOOTSTRAP, SEED


def mae(predicted, y):
    return np.abs(predicted - y).mean()


def error_measures(predicted, y):
    error = predicted - y
    return {
        "MAE": np.abs(error).mean(),
        "RMSE": (error**2).mean() ** 0.5,
        "R2": 1 - (error**2).sum() / ((y - y.mean()) ** 2).sum(),
        "bias": error.mean(),
    }


def interval(values):
    """Percentile interval at the 95% level."""
    return tuple(np.percentile(values, [2.5, 97.5]))


def bootstrap_gain(
    reference, predicted, y, people, rows=None, percent=False, n=N_BOOTSTRAP, seed=SEED
):
    """Reduction in absolute error from ``reference`` to ``predicted``.

    Positive values mean that ``predicted`` is more accurate. People, not rows, are resampled.
    Returns the estimate and the limits of its 95% interval, in points or in percent.
    """
    rows = np.ones(len(y), bool) if rows is None else np.asarray(rows)
    before, after = np.abs(reference - y)[rows], np.abs(predicted - y)[rows]
    unique, index = np.unique(np.asarray(people)[rows], return_inverse=True)
    per_person = np.column_stack(
        [np.bincount(index, before), np.bincount(index, after), np.bincount(index)]
    )

    def gain(total):
        if percent:
            return 100 * (1 - total[..., 1] / total[..., 0])
        return (total[..., 0] - total[..., 1]) / total[..., 2]

    draws = np.random.default_rng(seed).integers(0, len(unique), (n, len(unique)))
    return (gain(per_person.sum(axis=0)), *interval(gain(per_person[draws].sum(axis=1))))


def bootstrap_statistic(statistic, n_people, n=N_BOOTSTRAP, seed=SEED):
    """95% interval of ``statistic(indices)`` when people are resampled; undefined draws drop."""
    rng, values = np.random.default_rng(seed), []
    for _ in range(n):
        with np.errstate(all="ignore"):
            value = statistic(rng.integers(0, n_people, n_people))
        if np.isfinite(value):
            values.append(value)
    return interval(values)


def auc(score, positive):
    """Probability that a positive case scores higher than a negative one; ties count half."""
    if not 0 < positive.sum() < len(positive):
        return np.nan
    a, b = score[positive][:, None], score[~positive]
    return (a > b).mean() + 0.5 * (a == b).mean()


# ---------------------------------------------------------------- within-phase concordance
def comparable_pairs(y, phase, fold):
    """Pairs of people in the same phase and test fold whose scores differ (Phases 2-4)."""
    pairs = []
    for k in np.unique(fold):
        for h in (2, 3, 4):
            rows = np.where((fold == k) & (phase == h))[0]
            pairs += [(i, j) for i in rows for j in rows if i < j and y[i] != y[j]]
    return np.array(pairs)


def pair_agreement(predicted, y, pairs):
    """1 where the sicker person of a pair is identified, 0.5 where the prediction ties."""
    i, j = pairs.T
    direction = np.sign(predicted[i] - predicted[j]) * np.sign(y[i] - y[j])
    return (direction > 0) + 0.5 * (direction == 0)


def bootstrap_pairs(agreement, pairs, people, n=2000, seed=SEED):
    """Mean over pairs, with an interval from resampling people."""
    unique, index = np.unique(people, return_inverse=True)
    i, j = index[pairs[:, 0]], index[pairs[:, 1]]
    rng, values = np.random.default_rng(seed), []
    for _ in range(n):
        copies = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        weight = copies[i] * copies[j]
        values.append((agreement * weight).sum() / weight.sum())
    return (agreement.mean(), *interval(values))


def variance_shares(table):
    """Share of the variation in a rows x columns table due to rows, columns, interaction."""
    values = np.asarray(table, float)
    n_rows, n_columns = values.shape
    rows = values.mean(axis=1) - values.mean()
    columns = values.mean(axis=0) - values.mean()
    interaction = values - values.mean() - rows[:, None] - columns[None]
    squares = np.array(
        [n_columns * (rows**2).sum(), n_rows * (columns**2).sum(), (interaction**2).sum()]
    )
    return squares / squares.sum()
