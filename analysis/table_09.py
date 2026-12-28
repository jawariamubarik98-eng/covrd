"""Table 9: physiology added to the context and to the person's own answer, in three datasets.

Collects rows from the files the other scripts write and from results/archived/. Run it last.
"""

import pandas as pd

from cybersickness.config import (
    ARCHIVED,
    CORETURN_RESULTS,
    COVRD_DATA,
    COVRD_TABLES,
    RESULTS,
    VRWALKING_RESULTS,
)
from cybersickness.output import save_table

CONTEXT, ANSWER = "Added to the context", "Added to the person's own answer"


def covrd_six_features():
    main = pd.read_csv(COVRD_TABLES / "Table_03_main_results.csv").set_index("estimator").MAE
    table = pd.read_csv(COVRD_DATA / "physiology_by_modality.csv")
    table = table[table.modality == "EEG+HRV+Resp."].set_index("added_to")
    for start, base, reference in (
        (CONTEXT, "phase", main["Phase median (reference)"]),
        (ANSWER, "self-report", main["Self-report"]),
    ):
        row = table.loc[base]
        ridge = (row.MAE_always, row.gain_always, row.always_ci_low, row.always_ci_high)
        gated = (row.MAE_gated, row.gain_gated, row.gated_ci_low, row.gated_ci_high)
        yield (start, "COVRD, 6 features, ridge", 204, reference, *ridge)
        yield (start, "COVRD, 6 features, gated", 204, reference, *gated)


def covrd_networks():
    networks = pd.read_csv(ARCHIVED / "neural_networks.csv").set_index("network").MAE
    reference, best = networks["Reference"], networks.drop("Reference").min()
    label = f"COVRD, windows, best of {len(networks) - 1} networks"
    yield (CONTEXT, label, 206, reference, best, reference - best, None, None)


def covrd_detailed_features():
    table = pd.read_csv(COVRD_DATA / "physiology_104_features.csv").set_index("comparison")
    for model in ("ridge", "random forest"):
        row = table.loc[f"Physiology ({model}) added to the Phase 2 answer"]
        values = (row.comparison_MAE, row.MAE, row.gain, row.ci_low, row.ci_high)
        yield (ANSWER, f"COVRD, 104 features, {model}", 52, *values)


def vrwalking():
    table = pd.read_csv(VRWALKING_RESULTS / "sensors_to_minute_7.csv").set_index("comparison")
    for start, name in (
        (CONTEXT, "Sensors over the median"),
        (ANSWER, "Sensors added to the answer"),
    ):
        row = table.loc[name]
        values = (row.comparison_MAE, row.MAE, row.gain, row.ci_low, row.ci_high)
        yield (start, "VRWalking, wearable and tracking", 32, *values)


def coreturn():
    for row in pd.read_csv(CORETURN_RESULTS / "wearable_signals_added.csv").itertuples():
        errors = (row.MAE_answer, row.MAE_answer_and_signals)
        label = (
            f"CoReTurn, wearable, session {row.session_predicted} from session {row.session_asked}"
        )
        yield (ANSWER, label, row.n, *errors, row.gain, row.ci_low, row.ci_high)


def main():
    parts = (covrd_six_features, covrd_networks, covrd_detailed_features, vrwalking, coreturn)
    rows = [row for part in parts for row in part()]
    rows.sort(key=lambda row: row[0] != CONTEXT)
    columns = ["starting_point", "signals_and_model", "outcomes", "MAE_without_signals"]
    columns += ["MAE_with_signals", "gain", "ci_low", "ci_high"]
    save_table(RESULTS, "Table_09_physiology_in_three_datasets.csv", rows, columns)


if __name__ == "__main__":
    main()
