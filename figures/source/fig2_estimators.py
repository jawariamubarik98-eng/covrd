"""Fig. 2: what each estimator knows and does, with its accuracy (Table 3)."""

import pandas as pd

from cybersickness.config import COVRD_TABLES

from .tikz import ANSWER, CONTEXT, PHYSIOLOGY, number, picture

PHASE = (CONTEXT, "Driving phase")
MEDIAN = (CONTEXT, "Median")
EARLIER, LINE = (ANSWER, "Earlier answer"), (ANSWER, "Median line")
SENSORS = [(PHYSIOLOGY, "Six features"), (PHYSIOLOGY, "Ridge model")]
GATE = (PHYSIOLOGY, "Gain gate")

# heading, name in Table 3, building blocks
COLUMNS = [
    (("Training", "median"), "Training median", [MEDIAN]),
    (("Phase", "median"), "Phase median (reference)", [PHASE, MEDIAN]),
    (("Physiological", "estimator"), "Physiological", [PHASE, *SENSORS]),
    (("Reliability-", "aware"), "Reliability-aware", [PHASE, *SENSORS, GATE]),
    (("Previous score", "unchanged"), "Previous score, unchanged", [EARLIER]),
    (("Self-report", "estimator"), "Self-report", [PHASE, EARLIER, LINE]),
    (
        ("Self-report,", "gated physiology"),
        "Self-report, gated physiology",
        [PHASE, EARLIER, LINE, *SENSORS, GATE],
    ),
]
# column of Table 3, height (mm), value of a full bar, chance level, label
READOUTS = [
    ("MAE", -39.5, 18, None, "MAE (points)"),
    ("R2", -46, 1, None, r"R\textsuperscript{2}"),
    ("within_phase_concordance", -52.5, 1, 0.5, r"Within-phase\\concordance"),
]
SPACING, BAR = 22.6, 17  # mm
HIGHLIGHT = "Self-report"


def column(x, heading, blocks, results, highlight):
    if highlight:
        yield rf"\fill[ratl!55,rounded corners=2pt] ({x - 10.4}mm,9mm) rectangle ({x + 10.4}mm,-57.5mm);"
    title = r"\\".join(rf"\strut {word}" for word in heading)
    yield rf"\node[font=\hdr,align=center] at ({x}mm,4.6mm) {{{title}}};"
    for row, (colour, text) in enumerate(blocks):
        yield (
            rf"\node[box={colour},align=center,text width=16.2mm,inner sep=1.6pt,"
            rf"minimum height=4.3mm,font=\sml] at ({x}mm,{-2.6 - row * 5.4}mm) {{{text}}};"
        )

    used = {colour for colour, _ in blocks}
    colour = next(c for c in (ANSWER, PHYSIOLOGY, CONTEXT) if c in used)
    left, weight = x - BAR / 2, r"\bfseries" if highlight else ""
    for name, y, full, chance, _ in READOUTS:
        length = max(0, results[name] / full) * BAR
        yield (
            rf"\fill[gridc!70] ({left}mm,{y - 1.6}mm) rectangle ({x + BAR / 2}mm,{y - 0.2}mm);"
            rf"\fill[{colour}] ({left}mm,{y - 1.6}mm) rectangle ({left + length:.2f}mm,{y - 0.2}mm);"
        )
        if chance:
            at = left + BAR * chance
            yield rf"\draw[ink,line width=.6pt] ({at}mm,{y - 2.1}mm)--({at}mm,{y + 0.3}mm);"
        yield (
            rf"\node[font={{\sml{weight}}},anchor=south] at ({x}mm,{y - 0.3}mm) "
            rf"{{{number(results[name])}}};"
        )


def draw():
    table = pd.read_csv(COVRD_TABLES / "Table_03_main_results.csv").set_index("estimator")
    parts = []
    for i, (heading, name, blocks) in enumerate(COLUMNS):
        parts += column(i * SPACING, heading, blocks, table.loc[name], name == HIGHLIGHT)
    for _, y, _, _, label in READOUTS:
        parts.append(
            rf"\node[anchor=east,align=right,font=\lab] at (-11.5mm,{y + 0.4}mm) {{{label}}};"
        )
    parts.append(
        r"\node[anchor=east,align=right,font=\lab] at (-11.5mm,-13mm) "
        r"{What the\\estimator\\knows and\\does};"
        r"\draw[gridc,line width=.6pt] (-26mm,-34.6mm)--(146.8mm,-34.6mm);"
    )
    key = (
        (30, CONTEXT, "context"),
        (52, ANSWER, "the person's own answer"),
        (93, PHYSIOLOGY, "physiology"),
    )
    for x, colour, label in key:
        parts.append(
            rf"\node[box={colour},minimum width=4mm,minimum height=2.4mm,inner sep=0] at ({x}mm,-62mm) {{}};"
            rf"\node[anchor=west,font=\sml] at ({x + 2.5}mm,-62mm) {{{label}}};"
        )
    return picture(*parts)
