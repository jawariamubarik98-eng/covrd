"""Fig. 4: (a) every person's scores, (b) the Phase 2 answer against the final score."""

import pandas as pd

from cybersickness.config import COVRD_DATA, COVRD_TABLES, SICKEST_QUANTILE

from .tikz import ANSWER, CONTEXT, WORSE, picture, points

PHASES = (1, 2, 3, 4)
SCORES = [f"score_phase_{k}" for k in PHASES]


def trajectories(people):
    groups = (
        (0, CONTEXT, ".35", "square*", r"\textbf{All others}"),
        (1, ANSWER, ".4", "*", r"\textbf{Sickest}\\\textbf{quarter}"),
    )
    for sickest, colour, opacity, _, _ in groups:
        for scores in people.loc[people.sickest_quarter == sickest, SCORES].to_numpy():
            yield (
                rf"\addplot[{colour},line width=.45pt,opacity={opacity},forget plot] "
                rf"coordinates {{{points(PHASES, scores)}}};"
            )
    for sickest, colour, _, mark, label in groups:
        group = people[people.sickest_quarter == sickest]
        median = group[SCORES].median()
        yield (
            rf"\addplot[{colour},line width=1.5pt,mark={mark},mark size=2pt] "
            rf"coordinates {{{points(PHASES, (f'{m:.2f}' for m in median))}}};"
            rf"\node[anchor=west,align=left] at (axis cs:4.14,{median.iloc[-1]:.1f}) "
            rf"{{{label}\\{{\sml n = {len(group)}}}}};"
        )


def early_warning(people):
    rules = pd.read_csv(COVRD_TABLES / "Table_05_early_warning.csv")
    rule = rules[(rules.question_after_phase == 2) & (rules.rule == "Largest Youden J")]
    cutoff = rule.median_cutoff.item()
    lines = pd.read_csv(COVRD_TABLES / "Table_11_fitted_lines.csv")
    line = lines[(lines.question_after_phase == 2) & (lines.phase_predicted == 4)].iloc[0].round(2)
    threshold = people.score_phase_4.quantile(SICKEST_QUANTILE)
    yield (
        rf"\fill[ratl!60] (axis cs:{cutoff},{threshold}) rectangle (axis cs:64,130);"
        rf"\draw[ctx,densely dashed,line width=.6pt] (axis cs:{cutoff},-3)--(axis cs:{cutoff},130);"
        rf"\draw[ctx,densely dashed,line width=.6pt] (axis cs:-1.5,{threshold})--(axis cs:64,{threshold});"
        rf"\draw[rat,line width=1pt] (axis cs:0,{line.alpha})--(axis cs:63,{line.alpha + 63 * line.beta});"
    )
    sick, alert = people.sickest_quarter == 1, people.alert_after_phase_2 == 1
    outcomes = (
        ("caught", sick & alert, "*", 1.7, ANSWER, ANSWER, "south east", (63.5, 61)),
        ("missed", sick & ~alert, "triangle*", 2.3, WORSE, WORSE, "north west", (-1, 130)),
        ("false alarms", ~sick & alert, "square", 1.6, CONTEXT, "white", "south east", (63.5, -2)),
        ("cleared", ~sick & ~alert, "o", 1.6, CONTEXT, "white", "north west", (-1, 58)),
    )
    for label, rows, mark, size, colour, fill, anchor, (x, y) in outcomes:
        shown = people[rows]
        yield (
            rf"\addplot[only marks,mark={mark},mark size={size}pt,{colour},"
            rf"mark options={{line width=.6pt,fill={fill}}}] "
            rf"coordinates {{{points(shown.score_phase_2, shown.score_phase_4)}}};"
            rf"\node[anchor={anchor}] at (axis cs:{x},{y}) {{\textbf{{{len(shown)} {label}}}}};"
        )
    yield r"\node[anchor=west,font=\sml] at (axis cs:13.6,1.5) {cut-off};"


def draw():
    people = pd.read_csv(COVRD_DATA / "scores_60_participants.csv")
    return picture(
        r"\begin{groupplot}[group style={group size=2 by 1,horizontal sep=29mm},height=54mm,"
        r"scale only axis,ymin=-3,ymax=130,ytick={0,20,40,60,80,100,120},ymajorgrids]",
        r"\nextgroupplot[width=66mm,xmin=.9,xmax=4.1,xtick={1,2,3,4},"
        r"xticklabels={Phase 1,Phase 2,Phase 3,Phase 4},ylabel={Modified SSQ score},"
        r"title={(a) People separate as exposure builds}]",
        *trajectories(people),
        r"\nextgroupplot[width=66mm,xmin=-1.5,xmax=64,xtick={0,10,20,30,40,50,60},"
        r"xlabel={Score after Phase 2},title={(b) One answer midway against the end}]",
        *early_warning(people),
        r"\end{groupplot}",
    )
