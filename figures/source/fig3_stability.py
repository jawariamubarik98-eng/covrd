"""Fig. 3: (a) gain in 200 redraws of the folds, (b) gain for each person."""

import numpy as np
import pandas as pd

from cybersickness.config import COVRD_DATA

from .tikz import ANSWER, CONTEXT, PHYSIOLOGY, WORSE, number, picture

BIN = 0.25
# column of redraws_200.csv, colour, label, options and position of the label
ESTIMATORS = [
    ("MAE_physiological", PHYSIOLOGY, "Physiological", "align=center", (-2.3, 60)),
    ("MAE_reliability_aware", CONTEXT, "Reliability-aware", "align=left,anchor=west", (0.5, 88)),
    ("MAE_self_report", ANSWER, "Self-report", "align=center", (4.1, 60)),
]


def histogram(gain, colour):
    edges = np.arange(-4, 6.76, BIN)
    counts, _ = np.histogram(gain, edges)
    return "\n".join(
        rf"\fill[{colour},opacity=.85,draw=white,line width=.3pt] "
        rf"(axis cs:{left:.2f},0) rectangle (axis cs:{left + BIN:.2f},{count});"
        for left, count in zip(edges, counts)
        if count
    )


def draw():
    redraws = pd.read_csv(COVRD_DATA / "redraws_200.csv")
    people = pd.read_csv(COVRD_DATA / "gain_by_participant.csv").mean_gain_of_self_report
    better, worse = (people > 0).sum(), (people < 0).sum()

    parts = [
        r"\begin{groupplot}[group style={group size=2 by 1,horizontal sep=17mm},"
        r"height=50mm,scale only axis]",
        r"\nextgroupplot[width=86mm,xmin=-4.2,xmax=6.8,ymin=0,ymax=106,ytick={0,25,50,75,100},"
        r"xtick={-4,-2,0,2,4,6},xticklabels={\m4,\m2,0,2,4,6},"
        r"xlabel={Gain in MAE over the phase median (points; right of zero is better)},"
        r"ylabel={Redraws (of 200)},ymajorgrids,"
        r"title={(a) Who is held out: 200 redraws of the folds}]",
    ]
    labels = []
    for column, colour, name, options, (x, y) in ESTIMATORS:
        gain = redraws.MAE_phase_median - redraws[column]
        parts.append(histogram(gain, colour))
        spread = f"{number(gain.min())} to {number(gain.max())}"
        labels.append(
            rf"\node[{options}] at (axis cs:{x},{y}) {{\textbf{{{name}}}\\{{\sml {spread}}}}};"
        )
    parts += [r"\draw[ink!70,line width=.7pt] (axis cs:0,0)--(axis cs:0,106);", *labels]

    parts.append(
        rf"\nextgroupplot[width=62mm,xmin=0,xmax={len(people) + 1},ymin=-13,ymax=41,"
        r"xtick={1,10,20,30,40,52},ytick={-10,0,10,20,30,40},"
        r"yticklabels={\m10,0,10,20,30,40},xlabel={Participants, sorted},"
        r"ylabel={Mean gain of the self-report (points)},ymajorgrids,"
        rf"title={{(b) Who benefits: {better} of {len(people)} participants}}]"
    )
    for i, gain in enumerate(people):
        colour = ANSWER if gain > 0 else WORSE
        parts.append(
            rf"\fill[{colour}] (axis cs:{i + 0.62},0) rectangle (axis cs:{i + 1.38},{gain:.2f});"
        )
    parts += [
        rf"\draw[ink!70,line width=.6pt] (axis cs:0,0)--(axis cs:{len(people) + 1},0);",
        rf"\node[anchor=west] at (axis cs:15,17) {{\textbf{{{better} more accurate}}}};",
        rf"\node[anchor=east] at (axis cs:37,-7) {{\textbf{{{worse} less accurate}}}};",
        r"\end{groupplot}",
    ]
    return picture(*parts)
