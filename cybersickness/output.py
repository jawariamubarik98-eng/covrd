"""Writing result files."""

import pandas as pd

from .config import COVRD_TABLES

TEXT_VALUES = COVRD_TABLES / "Values_quoted_in_the_text.csv"


def save_table(folder, name, rows, columns=None, digits=4):
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows, columns=columns).round(digits)
    table.to_csv(folder / name, index=False)
    print(f"\n{name}\n{table.round(2).head(20).to_string(index=False)}")
    return table


def save_text_values(rows):
    """Add or update COVRD values that the paper quotes in its text and not in a table.

    Each row is ``(section, result, value, ci_low, ci_high, n, unit)``.
    """
    columns = ["section", "result", "value", "ci_low", "ci_high", "n", "unit"]
    new = pd.DataFrame(rows, columns=columns)
    new["n"] = new["n"].astype("Int64")
    for column in ("value", "ci_low", "ci_high"):
        new[column] = new[column].astype(float).round(4)
    if TEXT_VALUES.exists():
        old = pd.read_csv(TEXT_VALUES, dtype={"n": "Int64"})
        key = ["section", "result"]
        merged = old.set_index(key)
        for row in new.set_index(key).itertuples():
            merged.loc[row.Index, :] = list(row[1:])
        new = merged.reset_index()
    order = new.section.map(lambda s: (not s.startswith("Results"), s))
    new = new.iloc[sorted(range(len(new)), key=lambda i: (order.iloc[i], i))]
    TEXT_VALUES.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(TEXT_VALUES, index=False)
