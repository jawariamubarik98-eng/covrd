"""COVRD benchmark on the fixed folds (53 people, 204 phases).

Tables 3 and 4, Fig. 2, Fig. 3(b), Fig. 6 and the within-phase concordance.
"""

import numpy as np
import pandas as pd

from cybersickness import data as datasets
from cybersickness import estimators as est
from cybersickness.config import COVRD_DATA, COVRD_TABLES, SICKEST_QUANTILE
from cybersickness.evaluation import (
    bootstrap_gain,
    bootstrap_pairs,
    comparable_pairs,
    error_measures,
    mae,
    pair_agreement,
)
from cybersickness.output import save_table, save_text_values

LABELS = {
    "training_median": "Training median",
    "phase_median": "Phase median (reference)",
    "phase_mean": "Phase mean (not in the table)",
    "physiological": "Physiological",
    "reliability_aware": "Reliability-aware",
    "previous_score_unchanged": "Previous score, unchanged",
    "self_report": "Self-report",
    "self_report_plus_physiology": "Self-report, physiology always added (Table 9)",
    "self_report_gated_physiology": "Self-report, gated physiology",
}
MODALITIES = {
    "EEG": datasets.EEG,
    "HRV": datasets.HRV,
    "Resp.": datasets.RESPIRATION,
    "EEG+HRV": datasets.EEG + datasets.HRV,
    "EEG+Resp.": datasets.EEG + datasets.RESPIRATION,
    "HRV+Resp.": datasets.HRV + datasets.RESPIRATION,
    "EEG+HRV+Resp.": datasets.SIX_FEATURES,
}


def predict_all(phases, folds):
    """Out-of-fold predictions of every estimator."""
    features = datasets.SIX_FEATURES
    context, physio, gated, _ = est.correct_with_physiology(
        phases, folds, est.phase_median, features
    )
    answer, answer_physio, answer_gated, _ = est.correct_with_physiology(
        phases, folds, est.self_report, features
    )
    return {
        "training_median": est.out_of_fold(phases, folds, est.training_median),
        "phase_median": context,
        "phase_mean": est.out_of_fold(phases, folds, est.phase_mean),
        "physiological": physio,
        "reliability_aware": gated,
        "previous_score_unchanged": est.out_of_fold(phases, folds, est.previous_score),
        "self_report": answer,
        "self_report_plus_physiology": answer_physio,
        "self_report_gated_physiology": answer_gated,
    }


def main_results(predictions, y, people, pairs):
    """Table 3."""
    rows = []
    for name, label in LABELS.items():
        p = predictions[name]
        gain = bootstrap_gain(predictions["phase_median"], p, y, people)
        if name == "phase_median":
            gain = (0, None, None)
        agreement = bootstrap_pairs(pair_agreement(p, y, pairs), pairs, people)
        rows.append((label, *error_measures(p, y).values(), *agreement, *gain))
    columns = ["estimator", "MAE", "RMSE", "R2", "bias", "within_phase_concordance"]
    columns += ["concordance_ci_low", "concordance_ci_high"]
    columns += ["gain_over_phase_median", "gain_ci_low", "gain_ci_high"]
    save_table(COVRD_TABLES, "Table_03_main_results.csv", rows, columns)


def concordance_by_phase(predictions, y, phase, pairs):
    names = ["self_report", "physiological", "reliability_aware", "self_report_gated_physiology"]
    pair_phase, rows = phase[pairs[:, 0]], []
    for name in names:
        agreement = pair_agreement(predictions[name], y, pairs)
        for h in (2, 3, 4):
            here = pair_phase == h
            rows.append((LABELS[name], h, agreement[here].mean(), here.sum()))
    columns = ["estimator", "phase", "concordance", "pairs"]
    save_table(COVRD_TABLES, "Table_03b_concordance_by_phase.csv", rows, columns)


def gain_by_phase_and_severity(predictions, y, people, phase, fold):
    """Table 4. The upper quarter is defined by the training scores of each fold."""
    threshold = np.array([np.quantile(y[fold != k], SICKEST_QUANTILE) for k in fold])
    groups = {f"Phase {h}": phase == h for h in (2, 3, 4)}
    groups["Upper quarter of severity"] = y >= threshold
    groups["Lower three quarters"] = y < threshold
    reference, answer, rows = predictions["phase_median"], predictions["self_report"], []
    for label, here in groups.items():
        gain = bootstrap_gain(reference, answer, y, people, here)
        rows.append(
            (label, here.sum(), mae(reference[here], y[here]), mae(answer[here], y[here]), *gain)
        )
    columns = ["group", "n", "MAE_phase_median", "MAE_self_report", "gain", "ci_low", "ci_high"]
    save_table(COVRD_TABLES, "Table_04_gain_by_phase_and_severity.csv", rows, columns)


def physiology_by_modality(phases, folds, y, people):
    """Fig. 6: every modality and combination, added to the phase and to the person's answer."""
    rows = []
    for label, features in MODALITIES.items():
        for added_to, base in (("phase", est.phase_median), ("self-report", est.self_report)):
            reference, always, gated, used = est.correct_with_physiology(
                phases, folds, base, features
            )
            rows.append(
                (label, added_to)
                + bootstrap_gain(reference, always, y, people)
                + bootstrap_gain(reference, gated, y, people)
                + (100 * used.mean(), mae(always, y), mae(gated, y))
            )
    columns = ["modality", "added_to", "gain_always", "always_ci_low", "always_ci_high"]
    columns += ["gain_gated", "gated_ci_low", "gated_ci_high", "gate_use_pct"]
    columns += ["MAE_always", "MAE_gated"]
    return save_table(COVRD_DATA, "physiology_by_modality.csv", rows, columns)


def gain_by_participant(predictions, y, people, phase):
    """Fig. 3(b): mean gain of the self-report for each person with an earlier score."""
    gain = np.abs(predictions["phase_median"] - y) - np.abs(predictions["self_report"] - y)
    table = pd.DataFrame({"participant": people, "mean_gain_of_self_report": gain})[phase > 1]
    table = table.groupby("participant", as_index=False).mean()
    table = table.sort_values("mean_gain_of_self_report", ascending=False)
    save_table(COVRD_DATA, "gain_by_participant.csv", table)
    return table.mean_gain_of_self_report.to_numpy()


def main():
    phases, folds = datasets.load_covrd_phases(), datasets.load_covrd_folds()
    y, people, phase = (phases[c].to_numpy() for c in ("score", "participant", "phase"))
    fold = np.zeros(len(phases), int)
    for k, f in enumerate(folds):
        fold[phases.participant.isin(f["test"])] = k

    predictions = predict_all(phases, folds)
    table = pd.DataFrame(
        {"participant": people, "phase_4_condition": phases.condition, "phase": phase, "fold": fold}
    )
    table["observed_score"] = y
    for name, p in predictions.items():
        table[f"pred_{name}"] = p
    save_table(COVRD_DATA, "predictions_204_phases.csv", table)

    pairs = comparable_pairs(y, phase, fold)
    main_results(predictions, y, people, pairs)
    concordance_by_phase(predictions, y, phase, pairs)
    gain_by_phase_and_severity(predictions, y, people, phase, fold)
    modality = physiology_by_modality(phases, folds, y, people)
    person_gain = gain_by_participant(predictions, y, people, phase)

    answer, physio = predictions["self_report"], predictions["physiological"]
    unchanged = predictions["previous_score_unchanged"]
    difference = pair_agreement(answer, y, pairs) - pair_agreement(physio, y, pairs)
    best = modality[modality.added_to == "self-report"].nlargest(1, "gain_gated").iloc[0]
    worse = person_gain[person_gain < 0]

    a, b = "Results A. Self-report", "Results B. Ranking"
    c, h = "Results C. Person by person", "Results H. Physiology"
    n, none = len(y), (None, None)
    gated = predictions["reliability_aware"]
    save_text_values(
        [
            (
                a,
                "Self-report better than physiological",
                *bootstrap_gain(physio, answer, y, people),
                n,
                "points",
            ),
            (
                a,
                "Self-report better than reliability-aware",
                *bootstrap_gain(gated, answer, y, people),
                n,
                "points",
            ),
            (
                a,
                "Fitted line better than the previous score unchanged",
                *bootstrap_gain(unchanged, answer, y, people),
                n,
                "points",
            ),
            (a, "Bias of the previous score unchanged", (unchanged - y).mean(), *none, n, "points"),
            (
                b,
                "Concordance, self-report minus physiological",
                *bootstrap_pairs(difference, pairs, people),
                len(pairs),
                "concordance",
            ),
            (
                c,
                "People for whom the self-report was more accurate",
                (person_gain > 0).sum(),
                *none,
                len(person_gain),
                "people",
            ),
            (
                c,
                "Median gain over people",
                np.median(person_gain),
                *none,
                len(person_gain),
                "points",
            ),
            (c, "Largest gain", person_gain.max(), *none, None, "points"),
            (c, "Median loss among people who lost", np.median(worse), *none, len(worse), "points"),
            (c, "Largest loss", person_gain.min(), *none, None, "points"),
            (
                h,
                f"Largest gated gain ({best.modality} added to the self-report)",
                best.gain_gated,
                best.gated_ci_low,
                best.gated_ci_high,
                n,
                "points",
            ),
        ]
    )


if __name__ == "__main__":
    main()
