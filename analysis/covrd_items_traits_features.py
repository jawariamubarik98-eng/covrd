"""Alternatives to the full questionnaire answer in COVRD.

* one symptom item after Phase 2 instead of all 16 (single general-discomfort item fixed in advance)
* personal traits: age band, sex, VR use and anxiety
* the detailed set of 104 physiological features, alone and added to the Phase 2 answer

These parts need three files that are not in this repository. Each part is skipped if its file is
missing; data/README.md describes the files.
"""

import re

import numpy as np
import pandas as pd

from cybersickness import data as datasets
from cybersickness.added_features import (
    forest,
    from_answer,
    from_answer_and_features,
    from_features,
    from_median,
    one_person_folds,
    ridge,
)
from cybersickness.config import COVRD_DATA, DATA, SICKEST_QUANTILE
from cybersickness.evaluation import auc, bootstrap_gain, bootstrap_statistic, mae
from cybersickness.output import save_table, save_text_values

FOLDER = DATA / "covrd"
PRIMARY_ITEM = "general_discomfort"
COMPARISON = ["comparison", "MAE", "comparison_MAE", "gain", "ci_low", "ci_high"]


def compare(label, reference, predicted, y):
    gain = bootstrap_gain(reference, predicted, y, np.arange(len(y)))
    return (label, mae(predicted, y), mae(reference, y), *gain)


def auc_interval(score, sick):
    return bootstrap_statistic(lambda i: auc(score[i], sick[i]), len(score))


def numeric_columns(table, exclude):
    """Numeric columns with more than one value and more than half of the values present."""
    table = table.drop(columns=[c for c in exclude if c in table])
    table = table.apply(pd.to_numeric, errors="coerce")
    table = table.loc[:, table.notna().mean() > 0.5]
    return table.loc[:, table.nunique() > 1]


# ---------------------------------------------------------------- one item
def single_items(sickness):
    items = pd.read_csv(datasets.require(FOLDER / "ssq_items.csv"))
    names = [c for c in items if c not in ("pid", "phase")]
    assert PRIMARY_ITEM in names and not items.duplicated(["pid", "phase"]).any()
    total = items.set_index(["pid", "phase"])[names].sum(axis=1)
    gap = (total - sickness.stack().reindex(total.index)).abs()
    assert gap.max() < 0.11, "the 16 items do not add up to the released scores"

    y, folds = sickness[4].to_numpy(float), one_person_folds(len(sickness))
    sick, median = y >= np.quantile(y, SICKEST_QUANTILE), from_median(y, folds)
    after_phase_2 = items[items.phase == 2].set_index("pid").reindex(sickness.index)
    ordered = [PRIMARY_ITEM] + [n for n in names if n != PRIMARY_ITEM]
    answers = {"full 16-item score": sickness[2]} | {n: after_phase_2[n] for n in ordered}

    rows = []
    for name, answer in answers.items():
        x = answer.to_numpy(float)
        _, error, _, *gain = compare(name, median, from_answer(x, y, folds), y)
        label = name.replace("_", " ").capitalize()
        rows.append((label, error, *gain, auc(x, sick), *auc_interval(x, sick)))
    columns = ["item_after_phase_2", "MAE_phase_4", "gain_over_median", "ci_low", "ci_high"]
    columns += ["AUC_sickest_quarter", "AUC_ci_low", "AUC_ci_high"]
    save_table(COVRD_DATA, "single_symptom_items.csv", rows, columns)

    section, item = "Results D. Warning", rows[1]
    label = "One item (general discomfort) after Phase 2"
    save_text_values(
        [
            (section, f"{label}, gain for Phase 4", *item[2:5], len(y), "points"),
            (section, f"{label}, AUC", *item[5:8], len(y), "AUC"),
        ]
    )


# ---------------------------------------------------------------- personal traits
def code_age_bands(age):
    """Youngest band = 1, next = 2 and so on; the release gives age as text such as '25-34'."""
    first_number = age.astype(str).map(lambda text: float(re.search(r"\d+", text).group()))
    return first_number.rank(method="dense")


def personal_traits(sickness):
    people = pd.read_csv(datasets.require(FOLDER / "processed_demo_info.csv"))
    people["age"] = code_age_bands(people.age)
    people["pid"] = people.exp.astype(str) + "/" + people.subjects.astype(str)
    traits = numeric_columns(
        people.set_index("pid").reindex(sickness.index), ["exp", "subjects", "subject_exp"]
    )
    print("traits used:", list(traits))

    y, answer = sickness[4].to_numpy(float), sickness[2].to_numpy(float)
    X, folds = traits.to_numpy(), one_person_folds(len(y))
    median, from_phase_2 = from_median(y, folds), from_answer(answer, y, folds)
    from_traits = from_features(X, y, folds, ridge)
    both = from_answer_and_features(X, answer, y, folds, ridge)
    rows = [
        compare("Traits over the median", median, from_traits, y),
        compare("Phase 2 answer over traits", from_traits, from_phase_2, y),
        compare("Traits added to the Phase 2 answer", from_phase_2, both, y),
    ]
    save_table(COVRD_DATA, "personal_traits.csv", rows, COMPARISON)
    label = "Personal traits (age band, sex, VR use, anxiety), gain over the median"
    save_text_values(
        [
            ("Discussion", label, *rows[0][3:], len(y), "points"),
            (
                "Discussion",
                "Phase 2 answer better than personal traits",
                *rows[1][3:],
                len(y),
                "points",
            ),
        ]
    )


# ---------------------------------------------------------------- 104 features
def detailed_physiology(sickness):
    table = pd.read_csv(datasets.require(FOLDER / "all_features.csv"))
    folds = datasets.load_covrd_folds()
    in_folds = {person for fold in folds for person in fold["test"]}
    table = table[(table.phase == 2) & table.pid.isin(sickness.index)]
    table = table.drop_duplicates("pid").set_index("pid")
    table = table[table.index.isin(in_folds)]
    tests = [np.where(table.index.isin(fold["test"]))[0] for fold in folds]
    features = numeric_columns(
        table, ["phase", "exp", "subjects", "ssq", "nasa_tlx", "dass", "fold"]
    )
    answers = [c for c in features if re.search("ssq|sick|fms|nasa|dass", c.lower())]
    assert not answers, f"questionnaire columns among the features: {answers}"
    print(f"{len(table)} people, {features.shape[1]} features")

    y = sickness.loc[table.index, 4].to_numpy(float)
    answer, X = sickness.loc[table.index, 2].to_numpy(float), features.to_numpy()
    median, from_phase_2 = from_median(y, tests), from_answer(answer, y, tests)
    rows = [compare("Phase 2 answer over the median", median, from_phase_2, y)]
    for name, model in (("ridge", ridge), ("random forest", forest)):
        alone = from_features(X, y, tests, model)
        both = from_answer_and_features(X, answer, y, tests, model)
        rows += [
            compare(f"Physiology ({name}) over the median", median, alone, y),
            compare(f"Phase 2 answer over physiology ({name})", alone, from_phase_2, y),
            compare(f"Physiology ({name}) added to the Phase 2 answer", from_phase_2, both, y),
        ]
    save_table(COVRD_DATA, "physiology_104_features.csv", rows, COMPARISON)


def main():
    sickness = datasets.load_covrd_scores().sickness
    for part in (single_items, personal_traits, detailed_physiology):
        try:
            part(sickness)
        except datasets.MissingData as missing:
            print(f"skipped {part.__name__}: {missing}")


if __name__ == "__main__":
    main()
