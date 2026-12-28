"""COVRD analyses that need only questionnaires (60 people, one left out at a time).

Tables 5-8 and 11, Fig. 4, Fig. 5(a) and Fig. 8. One random generator is passed through the
steps, so their order in ``main`` fixes the published intervals and the draws of Fig. 8.
"""

import numpy as np
from scipy import stats

from cybersickness import data as datasets
from cybersickness import estimators as est
from cybersickness.config import (
    COVRD_DATA,
    COVRD_TABLES,
    N_BOOTSTRAP,
    SCORE_MAX,
    SEED,
    SICKEST_QUANTILE,
)
from cybersickness.estimators import leave_one_out_line, median_regression, with_intercept
from cybersickness.evaluation import auc, bootstrap_gain, interval, mae
from cybersickness.output import save_table, save_text_values

N = 60
PEOPLE = np.arange(N)
RULES = {
    "youden": "Largest Youden J",
    "sensitivity": "Sensitivity at least 0.80",
    "specificity": "Specificity at least 0.90",
}


# ---------------------------------------------------------------- when to ask
def exposure_and_distance(score, rng):
    """Table 6 and Fig. 5(a): every pair of question and later outcome."""
    rows, errors = [], {}
    for ask in (1, 2, 3):
        for target in range(ask + 1, 5):
            x, y = score[ask], score[target]
            answer, median = leave_one_out_line(with_intercept(x), y)
            errors[ask, target] = np.abs(median - y), np.abs(answer - y)
            sick = y >= np.quantile(y, SICKEST_QUANTILE)
            draws = rng.integers(0, N, (N_BOOTSTRAP, N))
            areas = [auc(x[d], sick[d]) for d in draws if 0 < sick[d].sum() < N]
            rows.append(
                (ask, target, target - ask, mae(median, y), mae(answer, y))
                + bootstrap_gain(median, answer, y, PEOPLE, percent=True)
                + bootstrap_gain(median, answer, y, PEOPLE)
                + (auc(x, sick), *interval(areas), stats.spearmanr(x, y)[0], sick.sum())
            )
    rows.sort(key=lambda row: (row[2], row[0]))
    columns = ["question_after_phase", "phase_predicted", "phases_ahead", "MAE_median"]
    columns += ["MAE_self_report", "error_reduction_pct", "pct_ci_low", "pct_ci_high"]
    columns += ["gain_points", "gain_ci_low", "gain_ci_high"]
    columns += ["AUC_sickest_quarter", "AUC_ci_low", "AUC_ci_high", "spearman", "n_sickest_quarter"]
    save_table(COVRD_TABLES, "Table_06_exposure_and_distance.csv", rows, columns)
    return errors


def differences_at_fixed_distance(errors, draws):
    """Does a later answer help more when the forecast is no shorter?"""

    def reduction(pair, people):
        median, answer = (e[people].mean(axis=-1) for e in errors[pair])
        return 100 * (1 - answer / median)

    rows = []
    for early, late in (((1, 2), (3, 4)), ((1, 2), (2, 3)), ((2, 3), (3, 4)), ((1, 3), (2, 4))):
        resampled = reduction(late, draws) - reduction(early, draws)
        estimate = reduction(late, PEOPLE) - reduction(early, PEOPLE)
        rows.append(("%d to %d" % early, "%d to %d" % late, estimate, *interval(resampled)))
    columns = ["earlier_question", "later_question"]
    columns += ["difference_in_error_reduction_pct_points", "ci_low", "ci_high"]
    save_table(COVRD_TABLES, "Table_06b_differences_at_fixed_distance.csv", rows, columns)


# ---------------------------------------------------------------- habit of using the scale
def partial_rank_correlation(x, y, controls):
    """Spearman correlation of x and y after the ranks of the controls are removed."""
    Z = with_intercept(*[stats.rankdata(c) for c in controls])

    def remainder(v):
        ranks = stats.rankdata(v)
        return ranks - Z @ np.linalg.lstsq(Z, ranks, rcond=None)[0]

    return np.corrcoef(remainder(x), remainder(y))[0, 1]


def scale_habit(scores, draws):
    """Table 7: three scores marked on the same slider after Phase 3, predicting Phase 4."""
    y = scores.sickness[4].to_numpy(float)
    sick, work, stress = (
        s[3].to_numpy(float) for s in (scores.sickness, scores.workload, scores.stress)
    )
    designs = {
        "Workload": [work],
        "Stress": [stress],
        "Workload and stress": [work, stress],
        "Sickness": [sick],
        "Sickness, workload and stress": [sick, work, stress],
    }
    rows, predicted = [], {}
    for label, columns in designs.items():
        predicted[label], median = leave_one_out_line(with_intercept(*columns), y)
        rows.append(
            (label, mae(predicted[label], y), *bootstrap_gain(median, predicted[label], y, PEOPLE))
        )
    rows.insert(0, ("None (median)", mae(median, y), None, None, None))
    names = ["score_after_phase_3", "MAE_phase_4", "gain_over_median", "ci_low", "ci_high"]
    save_table(COVRD_TABLES, "Table_07_scale_habit_control.csv", rows, names)

    def correlations(i):
        return (
            stats.spearmanr(sick[i], y[i])[0],
            partial_rank_correlation(sick[i], y[i], [work[i], stress[i]]),
            stats.spearmanr(work[i], y[i])[0],
            stats.spearmanr(stress[i], y[i])[0],
        )

    limits = np.array([correlations(d) for d in draws[:2000]])
    section = "Results F. Scale habit"
    combined = predicted["Workload and stress"]
    gain = bootstrap_gain(combined, predicted["Sickness"], y, PEOPLE)
    values = [
        (section, "Sickness score better than workload and stress combined", *gain, N, "points")
    ]
    labels = [
        "Spearman, sickness Phase 3 with Phase 4",
        "Partial rank correlation given workload and stress",
        "Spearman, workload Phase 3 with sickness Phase 4",
        "Spearman, stress Phase 3 with sickness Phase 4",
    ]
    for label, value, sample in zip(labels, correlations(PEOPLE), limits.T):
        values.append((section, label, value, *interval(sample), N, "correlation"))
    save_text_values(values)
    return predicted["Sickness"]


# ---------------------------------------------------------------- early warning
def choose_cutoff(score, sick, rule):
    """Cut-off on an earlier score, chosen from the training people by one of three rules."""
    cutoffs = np.unique(score)
    sensitivity = np.array([(score[sick] >= c).mean() for c in cutoffs])
    specificity = np.array([(score[~sick] < c).mean() for c in cutoffs])
    if rule == "youden":
        return cutoffs[np.argmax(sensitivity + specificity)]
    if rule == "sensitivity":
        return cutoffs[sensitivity >= 0.8].max()
    allowed = cutoffs[specificity >= 0.9]
    return allowed.min() if len(allowed) else np.inf


def early_warning(score):
    """Table 5: who is flagged when the cut-off comes from the other 59 people."""
    sick = score[4] >= np.quantile(score[4], SICKEST_QUANTILE)
    rows, alerts = [], {}
    for ask in (1, 2, 3):
        for rule, label in RULES.items():
            x = score[ask]
            others = [PEOPLE != i for i in PEOPLE]
            cutoffs = np.array([choose_cutoff(x[o], sick[o], rule) for o in others])
            flagged = alerts[ask, rule] = x >= cutoffs
            rows.append(
                (ask, label, flagged[sick].mean(), (~flagged[~sick]).mean(), flagged.mean())
                + (
                    sick[flagged].mean(),
                    flagged[sick].sum(),
                    (~flagged[~sick]).sum(),
                    np.median(cutoffs),
                )
            )
    columns = ["question_after_phase", "rule", "sensitivity", "specificity", "share_flagged", "ppv"]
    columns += ["caught_of_15", "cleared_of_45", "median_cutoff"]
    save_table(COVRD_TABLES, "Table_05_early_warning.csv", rows, columns)
    return sick, alerts[2, "youden"]


# ---------------------------------------------------------------- how many people are needed
def learning_curve(score, rng, repeats=300):
    """Fig. 8: fit the Phase 2 to Phase 4 line to a few people, test it on ten others."""
    x, y, rows = score[2], score[4], []
    for size in (4, 6, 8, 10, 15, 20, 30, 40, 50):
        errors = []
        for _ in range(repeats):
            order = rng.permutation(N)
            train, test = order[:size], order[50:]
            line = median_regression(with_intercept(x[train]), y[train])
            predicted = np.clip(with_intercept(x[test]) @ line, 0, SCORE_MAX)
            errors.append((mae(predicted, y[test]), mae(np.median(y[train]), y[test])))
        errors = np.array(errors)
        rows.append((size, *errors.mean(axis=0), *np.percentile(errors[:, 0], [25, 75])))
    columns = ["people_used_to_fit", "MAE_self_report", "MAE_median"]
    columns += ["self_report_MAE_q1", "self_report_MAE_q3"]
    save_table(COVRD_DATA, "learning_curve.csv", rows, columns)


# ---------------------------------------------------------------- added workload and stress
def workload_and_stress(scores, answer, median):
    """Table 8: the Phase 4 prediction within each added demand."""
    x, y = (scores.sickness[k].to_numpy(float) for k in (2, 4))
    condition, rng, rows = scores.condition.to_numpy(), np.random.default_rng(SEED), []
    for code, label in datasets.CONDITION_NAMES.items():
        here = condition == code
        members = np.where(here)[0]
        draws = members[rng.integers(0, len(members), (N_BOOTSTRAP, len(members)))]
        correlation = [stats.spearmanr(x[d], y[d])[0] for d in draws]
        rows.append(
            (
                "After Phase 2",
                label,
                here.sum(),
                mae(median[here], y[here]),
                mae(answer[here], y[here]),
            )
            + bootstrap_gain(median, answer, y, PEOPLE, here)
            + (stats.spearmanr(x[here], y[here])[0], *np.nanpercentile(correlation, [2.5, 97.5]))
        )

    phases, folds = datasets.load_covrd_phases(), datasets.load_covrd_folds()
    observed = phases.score.to_numpy()
    reference = est.out_of_fold(phases, folds, est.phase_median)
    self_report = est.out_of_fold(phases, folds, est.self_report)
    for code, label in datasets.CONDITION_NAMES.items():
        here = ((phases.phase == 4) & (phases.condition == code)).to_numpy()
        errors = (mae(p[here], observed[here]) for p in (reference, self_report))
        gain = bootstrap_gain(reference, self_report, observed, phases.participant, here)
        rows.append(("After Phase 3", label, here.sum(), *errors, *gain, None, None, None))
    columns = ["question", "phase_4_condition", "n", "MAE_median", "MAE_self_report"]
    columns += ["gain", "ci_low", "ci_high"]
    columns += ["spearman_phase2_phase4", "spearman_ci_low", "spearman_ci_high"]
    save_table(COVRD_TABLES, "Table_08_workload_and_stress.csv", rows, columns)

    indicators = with_intercept(condition == "2_Stress", condition == "3_MW_Stress")
    condition_only, _ = leave_one_out_line(indicators, y)
    gain = bootstrap_gain(median, condition_only, y, PEOPLE)
    label = "Assigned condition alone, gain over the median"
    save_text_values([("Results G. Conditions", label, *gain, N, "points")])


# ---------------------------------------------------------------- fitted lines and stability
def fitted_lines(score):
    """Table 11: median-regression lines fitted to all 60 people."""

    def line(ask, target, rng, n):
        design, y = with_intercept(score[ask]), score[target]
        draws = rng.integers(0, N, (n, N))
        slopes = [median_regression(design[d], y[d])[1] for d in draws]
        return (ask, target, *median_regression(design, y), *interval(slopes))

    rng = np.random.default_rng(SEED)
    rows = [line(k - 1, k, rng, 1000) for k in (2, 3, 4)]
    rows.append(line(2, 4, np.random.default_rng(SEED), 2000))
    columns = [
        "question_after_phase",
        "phase_predicted",
        "alpha",
        "beta",
        "beta_ci_low",
        "beta_ci_high",
    ]
    save_table(COVRD_TABLES, "Table_11_fitted_lines.csv", rows, columns)
    return rng


def intraclass_correlation(table):
    n, k = table.shape
    between = k * ((table.mean(axis=1) - table.mean()) ** 2).sum() / (n - 1)
    within = ((table - table.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return (between - within) / (between + (k - 1) * within)


def rank_stability(sickness, rng):
    """How far people keep their place in the group from phase to phase."""
    rows = []
    for phases in ([1, 2, 3, 4], [2, 3, 4]):
        ranks = sickness.rank()[phases].to_numpy()
        sample = [intraclass_correlation(ranks[d]) for d in rng.integers(0, N, (N_BOOTSTRAP, N))]
        label = f"Intraclass correlation of within-phase ranks, Phases {phases[0]}-4"
        rows.append(
            ("Discussion", label, intraclass_correlation(ranks), *interval(sample), N, "ICC")
        )
    save_text_values(rows)


def main():
    scores = datasets.load_covrd_scores()
    score = {k: scores.sickness[k].to_numpy(float) for k in (1, 2, 3, 4)}
    rng = np.random.default_rng(SEED)

    errors = exposure_and_distance(score, rng)
    draws = rng.integers(0, N, (N_BOOTSTRAP, N))
    differences_at_fixed_distance(errors, draws)
    from_phase_3 = scale_habit(scores, draws)
    sick, alert = early_warning(score)
    learning_curve(score, rng)

    from_phase_2, median = leave_one_out_line(with_intercept(score[2]), score[4])
    workload_and_stress(scores, from_phase_2, median)
    rank_stability(scores.sickness, fitted_lines(score))

    people = scores.sickness.add_prefix("score_phase_")
    people.insert(0, "phase_4_condition", scores.condition)
    people["sickest_quarter"] = sick.astype(int)
    people["predicted_phase_4_from_phase_2"] = from_phase_2
    people["alert_after_phase_2"] = alert.astype(int)
    save_table(COVRD_DATA, "scores_60_participants.csv", people.reset_index())

    values = []
    for k in (1, 2, 3, 4):
        for label, here in (("sickest quarter", sick), ("all others", ~sick)):
            name = f"Median score after Phase {k}, {label}"
            values.append(
                (
                    "Results D. Warning",
                    name,
                    np.median(score[k][here]),
                    None,
                    None,
                    here.sum(),
                    "points",
                )
            )
    gain = bootstrap_gain(from_phase_2, from_phase_3, score[4], PEOPLE)
    label = "Asking after Phase 3 instead of Phase 2, gain for Phase 4"
    values.append(("Discussion", label, *gain, N, "points"))
    save_text_values(values)


if __name__ == "__main__":
    main()
