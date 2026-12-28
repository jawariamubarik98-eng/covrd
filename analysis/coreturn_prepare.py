"""Turn the released CoReTurn pickle into one row per session, without names.

    python analysis/coreturn_prepare.py

Reads data/coreturn/raw_data2020.p and writes data/coreturn/sessions.csv. The pickle holds
participants' names. They are replaced by numbers here and are never written. A pickle can run
code when it is opened, so the reader below accepts only the pandas and NumPy types it needs.
"""

import pickle
import re

import numpy as np
import pandas as pd

from cybersickness.config import DATA
from cybersickness.data import require

ALLOWED_PANDAS = re.compile(
    r"^(DataFrame|Series|BlockManager|SingleBlockManager|Index|RangeIndex|Int64Index|Float64Index"
    r"|_new_Index|new_block|_unpickle_block|__pyx_unpickle\w*|_unpickle_\w+)$"
)
ALLOWED_NUMPY = {"ndarray", "dtype", "_reconstruct", "scalar", "_frombuffer"}
ALLOWED_BUILTINS = {"slice", "list", "dict", "set"}


class Record:
    """Stands in for the dataset's own classes and only holds their fields."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state)


class SafeReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("createDataset", "__main__"):
            return type(name, (Record,), {})
        if module.startswith("pandas.") and ALLOWED_PANDAS.match(name):
            if name in ("Int64Index", "Float64Index"):  # merged into Index in pandas 2
                return pd.Index
            return super().find_class(module, name)
        if module.startswith("numpy") and name in ALLOWED_NUMPY:
            return super().find_class(module, name)
        if module == "builtins" and name in ALLOWED_BUILTINS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed")


def main():
    with open(require(DATA / "coreturn" / "raw_data2020.p"), "rb") as file:
        tests = SafeReader(file).load()

    rows = []
    for test in tests.values():
        wearable = test.Empatica
        rows.append(
            {
                "name": str(test.Name),
                "ssq": float(test.SicknessLevel.SSQ),
                "heart_rate": float(np.mean(wearable.HR.HR)),
                "skin_conductance": float(np.mean(wearable.GSR.GSR)),
                "skin_conductance_sd": float(np.std(wearable.GSR.GSR)),
                "skin_temperature": float(np.mean(wearable.TEM.TEM)),
                "start": float(wearable.HR.E4_Time.iloc[0]),
            }
        )
    sessions = pd.DataFrame(rows)
    sessions["participant"] = pd.factorize(sessions.name)[0]
    sessions = sessions.sort_values(["participant", "start"])
    sessions["session"] = sessions.groupby("participant").cumcount() + 1
    # neither names nor recording times are kept
    sessions = sessions.drop(columns=["name", "start"])
    first = ["participant", "session"]
    sessions = sessions[first + [c for c in sessions if c not in first]]
    sessions.round(3).to_csv(DATA / "coreturn" / "sessions.csv", index=False)
    print(f"{sessions.participant.nunique()} people, {len(sessions)} sessions")


if __name__ == "__main__":
    main()
