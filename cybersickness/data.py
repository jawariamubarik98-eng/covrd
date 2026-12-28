"""Loading the three public datasets. See data/README.md for where each file comes from."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .config import DATA

EEG = [
    "frontal_mean_log_alpha_minus_log_theta",
    "posterior_mean_log_alpha_minus_log_theta",
]
HRV = ["mean_log_rr_ms", "mean_log_rmssd_ms"]
RESPIRATION = ["mean_resp_rate_hz", "mean_log_resp_sd_sensor_units"]
SIX_FEATURES = EEG + HRV + RESPIRATION

CONDITION_NAMES = {"1_MW": "Workload", "2_Stress": "Stress", "3_MW_Stress": "Both"}

VRWALKING_PEOPLE = 32
VRWALKING_ROWS_PER_PERSON = 840  # one row per second for 14 minutes


class MissingData(FileNotFoundError):
    """A dataset that has to be downloaded separately is not in the data folder."""


def require(path):
    if not path.exists():
        raise MissingData(f"{path.relative_to(DATA.parent)} not found. See data/README.md.")
    return path


def load_covrd_scores():
    """Questionnaire scores of the 60 participants, as one table (people x phases) per scale."""
    ratings = pd.read_csv(require(DATA / "covrd" / "processed_ratings.csv"))
    ratings["participant"] = ratings.exp + "/" + ratings.subjects

    def wide(column):
        return ratings.pivot(index="participant", columns="phase", values=column)

    sickness = wide("ssq")
    assert sickness.shape == (60, 4) and sickness.notna().all().all()
    condition = ratings.drop_duplicates("participant").set_index("participant").exp
    return SimpleNamespace(
        sickness=sickness,
        workload=wide("nasa_tlx"),
        stress=wide("dass"),
        condition=condition.reindex(sickness.index),
    )


def load_covrd_phases():
    """One row per phase with usable physiology: score, previous score and six features."""
    scores = load_covrd_scores()
    features = pd.read_csv(require(DATA / "covrd" / "six_physiological_features.csv"))
    phases = features.rename(columns={"participant_uid": "participant"})[
        ["participant", "phase"] + SIX_FEATURES
    ].copy()
    long = scores.sickness.stack()
    keys = list(zip(phases.participant, phases.phase))
    phases["score"] = [float(long[key]) for key in keys]
    phases["previous"] = [float(long[p, k - 1]) if k > 1 else np.nan for p, k in keys]
    phases["condition"] = phases.participant.map(scores.condition)
    return phases


def load_covrd_folds():
    """The five fixed outer folds of people, each with three inner folds."""
    return json.loads(require(DATA / "covrd" / "folds.json").read_text())


def random_folds(people, seed, n_outer=5, n_inner=3):
    """Divide people at random into outer test folds and inner validation folds."""
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(np.array(sorted(people))), n_outer)
    folds = []
    for i, test in enumerate(parts):
        train = np.concatenate([part for j, part in enumerate(parts) if j != i])
        inner = np.array_split(rng.permutation(train), n_inner)
        folds.append({"test": list(test), "inner": [{"validation": list(part)} for part in inner]})
    return folds


def load_vrwalking(columns=("fms",)):
    """VRWalking rows (one per second) with participant and minute numbers added."""
    path = require(DATA / "vrwalking" / "all_data_reac_time.csv")
    rows = pd.read_csv(path, usecols=list(columns))
    assert len(rows) == VRWALKING_PEOPLE * VRWALKING_ROWS_PER_PERSON, "unexpected file size"
    second = np.arange(len(rows))
    rows["participant"] = second // VRWALKING_ROWS_PER_PERSON
    rows["minute"] = second % VRWALKING_ROWS_PER_PERSON // 60 + 1
    return rows


def vrwalking_ratings(rows):
    """Spoken sickness rating (1-10) as a table of people x minutes."""
    by_minute = rows.groupby(["participant", "minute"]).fms
    assert (by_minute.nunique() == 1).all(), "ratings change within a minute"
    return by_minute.first().unstack().astype(float)
