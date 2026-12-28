"""Fig. 7: information about the person against the choice of learning algorithm (Table 10)."""

import pandas as pd

from cybersickness.config import COVRD_TABLES

from .tikz import ANSWER, CONTEXT, PHYSIOLOGY, picture

ROWS = (
    ("Phase, physiology", "Phase + physiology", PHYSIOLOGY),
    ("Phase", "Phase only", CONTEXT),
    ("Phase, answer, physiology", "Phase + answer + physiology", ANSWER),
    ("Phase, answer", "Phase + answer", ANSWER),
)
ALGORITHMS = (
    ("median_regression", "*", "median line"),
    ("ridge", "square*", "ridge"),
    ("support_vector", "triangle*", "support vector"),
    ("random_forest", "diamond*", "random forest"),
    ("gradient_boosting", "pentagon*", "boosting"),
)


def draw():
    table = pd.read_csv(COVRD_TABLES / "Table_10_information_by_algorithm.csv")
    table = table.set_index("information")
    parts = [
        r"\begin{axis}[width=48mm,height=42mm,scale only axis,xmin=8.5,xmax=20.5,ymin=.4,ymax=4.6,"
        r"y dir=reverse,axis y line=none,xmajorgrids,xtick={9,11,13,15,17,19},"
        r"xlabel={MAE for new participants (points)}]"
    ]
    for i, (name, label, colour) in enumerate(ROWS, 1):
        errors = table.loc[name]
        parts.append(
            rf"\fill[{colour}!14] (axis cs:{errors.min() - 0.25:.2f},{i - 0.4}) "
            rf"rectangle (axis cs:{errors.max() + 0.25:.2f},{i + 0.4});"
            rf"\node[anchor=east,font=\lab] at ([xshift=-1.5mm]axis cs:8.5,{i}) {{{label}}};"
        )
        for j, (algorithm, mark, _) in enumerate(ALGORITHMS):
            parts.append(
                rf"\addplot[only marks,mark={mark},mark size=2pt,{colour},"
                rf"mark options={{fill={colour},draw={colour}}}] "
                rf"coordinates {{({errors[algorithm]:.2f},{i - 0.28 + 0.14 * j:.2f})}};"
            )
    parts.append(r"\end{axis}")
    for j, (_, mark, label) in enumerate(ALGORITHMS):  # key, in two rows
        x, y = -24 + (j % 3) * 27, -13.5 - (j // 3) * 4
        parts.append(
            rf"\draw plot[only marks,mark={mark},mark size=1.9pt,mark options={{fill=ink,draw=ink}}] "
            rf"coordinates {{({x}mm,{y}mm)}};"
            rf"\node[anchor=west,font=\sml] at ({x + 1.2}mm,{y}mm) {{{label}}};"
        )
    return picture(*parts)
