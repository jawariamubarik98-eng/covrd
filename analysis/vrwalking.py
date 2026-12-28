"""VRWalking: one spoken rating a minute from 32 people.

Fig. 5(b, c), the midpoint question at minute 7 and the sensor rows of Table 9. Needs
data/vrwalking/all_data_reac_time.csv.
"""

import numpy as np
from scipy import stats

from cybersickness import data as datasets
from cybersickness.added_features import (
    from_answer,
    from_answer_and_features,
    from_features,
    from_median,
    one_person_folds,
    ridge,
)
from cybersickness.config import N_BOOTSTRAP, SEED, SICKEST_QUANTILE, VRWALKING_RESULTS
from cybersickness.estimators import leave_one_out_line, with_intercept
from cybersickness.evaluation import auc, bootstrap_gain, bootstrap_statistic, mae
from cybersickness.output import save_table

N = datasets.VRWALKING_PEOPLE
PEOPLE = np.arange(N)
MINUTES = 14
MIDPOINT = 7  # chosen in advance as half of the session
LAST_MINUTES = [12, 13, 14]  # the outcome for the midpoint question is their mean


def percent_reduction(errors, pairs, people):
    """Reduction in error pooled over several (question, outcome) pairs of minutes."""
    before = sum(errors[pair][0][people].sum(axis=-1) for pair in pairs)
    after = sum(errors[pair][1][people].sum(axis=-1) for pair in pairs)
    return 100 * (1 - after / before)


def every_pair_of_minutes(ratings):
    """Fig. 5(b)."""
    rows, errors = [], {}
    for ask in range(1, MINUTES):
        for target in range(ask + 1, MINUTES + 1):
            x, y = ratings[ask].to_numpy(), ratings[target].to_numpy()
            answer, median = leave_one_out_line(with_intercept(x), y, upper=None)
            before, after = np.abs(median - y), np.abs(answer - y)
            errors[ask, target] = before, after
            rho = stats.spearmanr(x, y)[0]
            reduction = 100 * (1 - after.mean() / before.mean())
            rows.append((ask, target, reduction, before.mean(), after.mean(), rho))
    columns = ["minute_asked", "minute_predicted", "error_reduction_pct"]
    columns += ["MAE_median", "MAE_answer", "spearman"]
    save_table(VRWALKING_RESULTS, "every_pair_of_minutes.csv", rows, columns)
    return errors


def fixed_distance(ratings, errors):
    """Fig. 5(c), and early against late questions at the same distance."""
    draws = np.random.default_rng(SEED).integers(0, N, (N_BOOTSTRAP, N))
    rows = []
    for distance in (2, 4, 6, 8):
        for ask in range(1, MINUTES + 1 - distance):
            pair = [(ask, ask + distance)]
            sample = percent_reduction(errors, pair, draws)
            rho = stats.spearmanr(ratings[ask], ratings[ask + distance])[0]
            limits = np.nanpercentile(sample, [2.5, 97.5])
            rows.append((distance, ask, percent_reduction(errors, pair, PEOPLE), *limits, rho))
    columns = [
        "minutes_ahead",
        "minute_asked",
        "error_reduction_pct",
        "ci_low",
        "ci_high",
        "spearman",
    ]
    save_table(VRWALKING_RESULTS, "fixed_distance.csv", rows, columns)

    rows = []
    for distance in (3, 4, 5, 6, 7):
        early = [(ask, ask + distance) for ask in (1, 2, 3)]
        late = [(ask, ask + distance) for ask in (5, 6, 7)]
        a, b = (percent_reduction(errors, pairs, PEOPLE) for pairs in (early, late))
        sample = percent_reduction(errors, late, draws) - percent_reduction(errors, early, draws)
        rows.append((distance, a, b, b - a, *np.nanpercentile(sample, [2.5, 97.5])))
    columns = ["minutes_ahead", "reduction_pct_asked_at_1_to_3", "reduction_pct_asked_at_5_to_7"]
    columns += ["difference", "ci_low", "ci_high"]
    save_table(VRWALKING_RESULTS, "early_and_late_questions.csv", rows, columns)


def one_question_for_the_end(rows, ratings):
    """A single rating, or the sensors up to minute 7, predicting the last three minutes."""
    y, folds = ratings[LAST_MINUTES].mean(axis=1).to_numpy(), one_person_folds(N)
    sick, median = y >= np.quantile(y, SICKEST_QUANTILE), from_median(y, folds)

    table = []
    for minute in range(1, 11):
        x = ratings[minute].to_numpy()
        answer = from_answer(x, y, folds)
        limits = bootstrap_statistic(lambda i: auc(x[i], sick[i]), N)
        table.append(
            (minute, (x == x.min()).sum(), mae(median, y), mae(answer, y))
            + bootstrap_gain(median, answer, y, PEOPLE)
            + (auc(x, sick), *limits)
        )
    columns = ["minute_asked", "people_at_lowest_rating", "MAE_median", "MAE_answer"]
    columns += ["gain", "gain_ci_low", "gain_ci_high"]
    columns += ["AUC_sickest_quarter", "AUC_ci_low", "AUC_ci_high"]
    save_table(VRWALKING_RESULTS, "one_question_for_the_last_minutes.csv", table, columns)

    X, x = sensor_features(rows), ratings[MIDPOINT].to_numpy()
    answer = from_answer(x, y, folds)
    sensors = from_features(X, y, folds, ridge)
    both = from_answer_and_features(X, x, y, folds, ridge)
    table = []
    for label, reference, predicted in (
        ("Sensors over the median", median, sensors),
        ("Answer over sensors", sensors, answer),
        ("Sensors added to the answer", answer, both),
    ):
        gain = bootstrap_gain(reference, predicted, y, PEOPLE)
        table.append((label, mae(predicted, y), mae(reference, y), *gain))
    columns = ["comparison", "MAE", "comparison_MAE", "gain", "ci_low", "ci_high"]
    save_table(VRWALKING_RESULTS, "sensors_to_minute_7.csv", table, columns)


def sensor_features(rows):
    """Mean and SD of heart rate, skin conductance, pupil size and head movement to minute 7."""
    step = rows[["HMDPos_X", "HMDPos_Y", "HMDPos_Z"]].diff().pow(2).sum(axis=1).pow(0.5)
    first_row = np.arange(len(rows)) % datasets.VRWALKING_ROWS_PER_PERSON == 0
    pupils = rows[["Left_Diameter", "Right_Diameter"]]
    signals = rows[["participant", "minute", "HR", "GSR"]].assign(
        pupil=pupils.where(pupils > 0).mean(axis=1), head_movement=step.where(~first_row)
    )
    signals = signals[signals.minute <= MIDPOINT].drop(columns="minute").groupby("participant")
    return np.column_stack([signals.mean().to_numpy(), signals.std().to_numpy()])


def main():
    columns = ["fms", "HR", "GSR", "Left_Diameter", "Right_Diameter"]
    rows = datasets.load_vrwalking(columns + ["HMDPos_X", "HMDPos_Y", "HMDPos_Z"])
    ratings = datasets.vrwalking_ratings(rows)
    errors = every_pair_of_minutes(ratings)
    fixed_distance(ratings, errors)
    one_question_for_the_end(rows, ratings)


if __name__ == "__main__":
    main()
