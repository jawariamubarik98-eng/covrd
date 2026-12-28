"""Fig. 6: what each modality adds to the driving phase (a) and to the person's answer (b)."""

import pandas as pd

from cybersickness.config import COVRD_DATA

from .tikz import CONTEXT, PHYSIOLOGY, picture

LABELS = {
    "EEG": "EEG",
    "HRV": "HRV",
    "Resp.": "Respiration",
    "EEG+HRV": "EEG + HRV",
    "EEG+Resp.": "EEG + respiration",
    "HRV+Resp.": "HRV + respiration",
    "EEG+HRV+Resp.": "All three",
}
PANELS = (
    ("phase", "(a) Added to the driving phase"),
    ("self-report", "(b) Added to the person's own answer"),
)
# columns in physiology_by_modality.csv, colour, marker, marker size, vertical shift
MODES = (
    (("gain_always", "always_ci_low", "always_ci_high"), PHYSIOLOGY, "*", 1.9, -0.17),
    (("gain_gated", "gated_ci_low", "gated_ci_high"), CONTEXT, "square*", 1.6, 0.17),
)


def draw():
    table = pd.read_csv(COVRD_DATA / "physiology_by_modality.csv").set_index(
        ["added_to", "modality"]
    )
    parts = [
        r"\begin{groupplot}[group style={group size=2 by 1,horizontal sep=9mm},width=62mm,"
        r"height=43mm,scale only axis,axis y line=none,xmajorgrids,y dir=reverse,ymin=.3,ymax=7.7,"
        r"xmin=-4.8,xmax=1.6,xtick={-4,-3,-2,-1,0,1},xticklabels={\m4,\m3,\m2,\m1,0,1}]"
    ]
    for base, title in PANELS:
        parts.append(
            rf"\nextgroupplot[title={{{title}}},title style={{at={{(0,1.02)}},anchor=south west}}]"
            r"\draw[ink!70,line width=.7pt] (axis cs:0,.3)--(axis cs:0,7.7);"
        )
        for i, (modality, label) in enumerate(LABELS.items(), 1):
            row = table.loc[(base, modality)]
            for columns, colour, mark, size, shift in MODES:
                gain, low, high = row[list(columns)]
                fill = colour if low > 0 or high < 0 else "white"  # filled: interval excludes 0
                parts.append(
                    rf"\draw[{colour},line width=.9pt] (axis cs:{low:.3f},{i + shift})"
                    rf"--(axis cs:{high:.3f},{i + shift});"
                    rf"\addplot[only marks,mark={mark},mark size={size}pt,{colour},"
                    rf"mark options={{line width=.8pt,fill={fill}}}] "
                    rf"coordinates {{({gain:.3f},{i + shift})}};"
                )
            if base == "phase":
                parts.append(rf"\node[anchor=east] at ([xshift=-2mm]axis cs:-4.8,{i}) {{{label}}};")
    parts += [
        r"\end{groupplot}",
        r"\node[anchor=north] at ([yshift=-5.5mm,xshift=4.5mm]group c1r1.south east) "
        r"{Gain in MAE (points; right of zero is better)};",
        r"\begin{scope}[shift={($(group c1r1.south west)+(16mm,-12.5mm)$)},font=\sml]"
        r"\draw[phy,line width=.9pt] (-2.5mm,0)--(2.5mm,0);\fill[phy] (0,0) circle (1.9pt);"
        r"\node[anchor=west] at (3.5mm,0) {correction always applied};"
        r"\draw[ctx,line width=.9pt] (47.5mm,0)--(52.5mm,0);"
        r"\fill[ctx] (50mm,0) +(-1.6pt,-1.6pt) rectangle +(1.6pt,1.6pt);"
        r"\node[anchor=west] at (53.5mm,0) {used only when predicted to help};\end{scope}",
    ]
    return picture(*parts)
