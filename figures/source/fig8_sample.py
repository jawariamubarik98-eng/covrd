"""Fig. 8: how many people are needed to fit the line from Phase 2 to Phase 4."""

import pandas as pd

from cybersickness.config import COVRD_DATA

from .tikz import picture, points


def draw():
    table = pd.read_csv(COVRD_DATA / "learning_curve.csv")

    def path(column):
        return points(table.people_used_to_fit, table[column].map("{:.2f}".format))

    return picture(
        r"\begin{axis}[width=62mm,height=36mm,scale only axis,xmin=0,xmax=52,ymin=5,ymax=32,"
        r"xtick={4,10,20,30,40,50},ytick={10,15,20,25,30},xlabel={Participants used to fit the line},"
        r"ylabel={MAE for the Phase 4 score},ymajorgrids]",
        rf"\addplot[draw=none,name path=u,forget plot] coordinates {{{path('self_report_MAE_q3')}}};",
        rf"\addplot[draw=none,name path=l,forget plot] coordinates {{{path('self_report_MAE_q1')}}};",
        r"\addplot[rat,opacity=.15,forget plot] fill between[of=u and l];",
        r"\addplot[ctx,line width=1pt,mark=square*,mark size=1.5pt] "
        rf"coordinates {{{path('MAE_median')}}};",
        r"\addplot[rat,line width=1pt,mark=*,mark size=1.7pt] "
        rf"coordinates {{{path('MAE_self_report')}}};",
        r"\node[anchor=south east] at (axis cs:51,26.6) {\textbf{Median of the same people}};",
        r"\node[anchor=north east] at (axis cs:51,10.4) {\textbf{Line from the Phase 2 answer}};",
        r"\end{axis}",
    )
