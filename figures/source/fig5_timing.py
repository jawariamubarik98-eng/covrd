"""Fig. 5: when to ask, in COVRD (a) and VRWalking (b, c)."""

import pandas as pd

from cybersickness.config import COVRD_TABLES, VRWALKING_RESULTS

from .tikz import ANSWER, CONTEXT, PHYSIOLOGY, picture, points

CELL = 3.35  # mm, one minute in panel (b)
COLOUR_MAX = 90  # % reduction shown in the darkest colour
FLOOR = -42  # panel (c) is cut off here


def shade(percent):
    return f"rat!{round(max(0, min(COLOUR_MAX, percent)) / COLOUR_MAX * 92)}!white"


def covrd_panel():
    table = pd.read_csv(COVRD_TABLES / "Table_06_exposure_and_distance.csv")
    yield (
        r"\begin{axis}[name=a,width=43mm,height=48mm,scale only axis,xmin=.6,xmax=3.5,"
        r"ymin=-5,ymax=72,xtick={1,2,3},xlabel={Phase after which we ask},"
        r"ylabel={Reduction in error (\%)},ymajorgrids,"
        r"title={(a) COVRD, by forecast distance},title style={at={(0,1.02)},anchor=south west}]"
    )
    styles = (
        (1, ANSWER, "*", -0.06),
        (2, PHYSIOLOGY, "square*", 0.0),
        (3, CONTEXT, "triangle*", 0.06),
    )
    for ahead, colour, mark, shift in styles:
        rows = table[table.phases_ahead == ahead]
        x = rows.question_after_phase + shift
        for at, low, high in zip(x, rows.pct_ci_low, rows.pct_ci_high):
            yield rf"\draw[{colour},line width=.9pt] (axis cs:{at},{low:.1f})--(axis cs:{at},{high:.1f});"
        yield (
            rf"\addplot[{colour},line width=1pt,mark={mark},mark size=2pt] "
            rf"coordinates {{{points(x, rows.error_reduction_pct.map('{:.1f}'.format))}}};"
        )
    yield (
        r"\node[anchor=south,font=\sml] at (axis cs:2.9,66.5) {one phase};"
        r"\node[anchor=west,font=\sml] at (axis cs:2.05,20) {two phases};"
        r"\node[anchor=west,font=\sml] at (axis cs:1.16,4) {three phases};\end{axis}"
    )


def every_pair_panel():
    table = pd.read_csv(VRWALKING_RESULTS / "every_pair_of_minutes.csv")
    yield r"\begin{scope}[shift={(61.5mm,0mm)}]"
    size = CELL - 0.15
    for row in table.itertuples():
        x, y = (row.minute_predicted - 2) * CELL, (row.minute_asked - 1) * CELL
        yield (
            rf"\fill[{shade(row.error_reduction_pct)}] ({x:.2f}mm,{y:.2f}mm) "
            rf"rectangle ++({size:.2f}mm,{size:.2f}mm);"
        )
    for minute in range(2, 15, 2):
        yield rf"\node[font=\sml,anchor=north] at ({(minute - 1.5) * CELL:.2f}mm,-.8mm) {{{minute}}};"
    for minute in range(1, 14, 2):
        yield rf"\node[font=\sml,anchor=east] at (-.6mm,{(minute - 0.5) * CELL:.2f}mm) {{{minute}}};"
    middle, key = 6.5 * CELL, 10.6 * CELL
    yield (
        rf"\node[anchor=north] at ({middle}mm,-4.6mm) {{Minute predicted}};"
        rf"\node[rotate=90,anchor=south] at (-5.2mm,{middle}mm) {{Minute at which we ask}};"
        rf"\node[font=\hdr,anchor=south west,inner xsep=0] at (0,{14.32 * CELL + 1.7}mm) "
        r"{(b) VRWalking, every pair of minutes};"
    )
    for i in range(40):  # colour key
        colour = shade(i * COLOUR_MAX / 39)
        yield rf"\fill[{colour}] ({1.5 + i * 0.5}mm,{key:.2f}mm) rectangle ++(.52mm,2.2mm);"
    yield (
        rf"\node[font=\sml,anchor=north] at (1.5mm,{key - 0.2:.2f}mm) {{0}};"
        rf"\node[font=\sml,anchor=north] at (21mm,{key - 0.2:.2f}mm) {{{COLOUR_MAX}\%}};"
        rf"\node[font=\sml,anchor=south] at (11.5mm,{key + 2.3:.2f}mm) {{reduction in error}};"
        r"\end{scope}"
    )


def fixed_distance_panel():
    table = pd.read_csv(VRWALKING_RESULTS / "fixed_distance.csv")
    yield (
        r"\begin{axis}[at={(120mm,0)},anchor=south west,width=45mm,height=48mm,scale only axis,"
        rf"xmin=.6,xmax=10.4,ymin={FLOOR},ymax=100,xtick={{1,2,...,10}},"
        r"ytick={-40,-20,0,20,40,60,80,100},yticklabels={\m40,\m20,0,20,40,60,80,100},"
        r"xlabel={Minute at which we ask},ylabel={Reduction in error (\%)},ylabel shift=-3pt,"
        r"ymajorgrids,title={(c) VRWalking, fixed distance},"
        r"title style={at={(0,1.02)},anchor=south west}]"
    )
    for ahead, colour, mark in ((4, ANSWER, "*"), (6, PHYSIOLOGY, "square*")):
        rows = table[table.minutes_ahead == ahead]
        limits = {"u": rows.ci_high, "l": rows.ci_low.clip(lower=FLOOR)}
        for side, values in limits.items():
            path = points(rows.minute_asked, values.map("{:.1f}".format))
            yield rf"\addplot[draw=none,name path={side}{ahead},forget plot] coordinates {{{path}}};"
        path = points(rows.minute_asked, rows.error_reduction_pct.map("{:.1f}".format))
        yield (
            rf"\addplot[{colour},opacity=.14,forget plot] fill between[of=u{ahead} and l{ahead}];"
            rf"\addplot[{colour},line width=1pt,mark={mark},mark size=1.6pt] coordinates {{{path}}};"
        )
    yield (
        r"\draw[ink!60,line width=.5pt] (axis cs:.6,0)--(axis cs:10.4,0);"
        r"\draw[rat,line width=1pt] (axis cs:5.5,-13)--(axis cs:6.7,-13);"
        r"\fill[rat] (axis cs:6.1,-13) circle (1.6pt);"
        r"\node[anchor=west,font=\sml] at (axis cs:6.75,-13) {4 min ahead};"
        r"\draw[phy,line width=1pt] (axis cs:5.5,-27)--(axis cs:6.7,-27);"
        r"\fill[phy] ([xshift=-1.5pt,yshift=-1.5pt]axis cs:6.1,-27) "
        r"rectangle ([xshift=1.5pt,yshift=1.5pt]axis cs:6.1,-27);"
        r"\node[anchor=west,font=\sml] at (axis cs:6.75,-27) {6 min ahead};\end{axis}"
    )


def draw():
    return picture(*covrd_panel(), *every_pair_panel(), *fixed_distance_panel())
