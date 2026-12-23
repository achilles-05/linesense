"""Shared look: colours, header, tiles and chart styling."""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import SHIFT_START_H

ROOT = Path(__file__).resolve().parents[1]
CREDIT = "Made by Shreeji Kumawat out of interest in Orora's work. Uses public and simulated data only."

# Grey means normal. Colour is saved for data series and for things that need attention.
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"
INK, MUTED, GRID, AXIS, CARD = "#efefef", "#a3a5a8", "#2a2c2f", "#474747", "#191a1c"
REJECT_COLOURS = {"dent": BLUE, "contam": ORANGE, "print": AQUA}

CSS = """
<style>
.block-container {max-width: 1280px; padding-top: 4.2rem; padding-bottom: 3rem;}
.ls-credit {color: #c9cbce; font-size: .95rem; border-left: 3px solid #338ced; padding-left: .7rem; margin: 0 0 .9rem 0;}
.ls-title {font-size: 1.75rem; font-weight: 650; line-height: 1.2; margin: 0;}
.ls-lead {color: #a3a5a8; font-size: 1.02rem; margin: .25rem 0 .2rem 0; max-width: 100ch;}
.ls-tiles {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .7rem;}
.ls-tile {background: #191a1c; border: 1px solid #2e3033; border-radius: .5rem; padding: .75rem .95rem;}
.ls-tile .l {color: #a3a5a8; font-size: .88rem;}
.ls-tile .v {font-size: 1.7rem; font-weight: 600; line-height: 1.25;}
.ls-tile .d {color: #a3a5a8; font-size: .85rem;}
.ls-tile.hero .v {font-size: 3rem; line-height: 1.05;}
.ls-banner {display: flex; gap: .7rem; align-items: center; border-radius: .5rem; padding: .7rem 1rem;
            background: #191a1c; border: 1px solid #2e3033; font-size: 1.02rem;}
.ls-banner .i {font-size: 1.15rem; line-height: 1;}
.ls-banner.bad {border-color: #dc3c3d; background: #2a1719;}
.ls-banner.warn {border-color: #8a6a1c; background: #26200f;}
.ls-banner .s {color: #c9cbce;}
.ls-line {display: flex; align-items: stretch; gap: .45rem; flex-wrap: nowrap;}
.ls-m {flex: 1 1 0; min-width: 0; background: #191a1c; border: 1px solid #2e3033; border-radius: .5rem;
       padding: .6rem .7rem; position: relative;}
.ls-m.neck {border: 2px solid #338ced;}
.ls-m .n {font-weight: 600;}
.ls-m .s {font-size: .88rem; white-space: nowrap;}
.ls-m .p {color: #a3a5a8; font-size: .84rem;}
.ls-m .tag {display: inline-block; margin-top: .35rem; background: #338ced; color: #fff; font-size: .76rem;
            font-weight: 600; border-radius: 1rem; padding: .08rem .55rem;}
.ls-use {display: flex; height: 8px; gap: 2px; margin: .45rem 0 .3rem 0; border-radius: 4px; overflow: hidden;}
.ls-use i {display: block; height: 100%;}
.ls-b {flex: 0 0 58px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: .2rem;
       color: #a3a5a8; font-size: .8rem;}
.ls-b .t {width: 26px; height: 52px; border: 1px solid #5a5d61; border-radius: 4px; display: flex; align-items: flex-end;
          background: #141516; overflow: hidden;}
.ls-b .t i {display: block; width: 100%; background: #6aabf1;}
.ls-key {display: flex; gap: 1.1rem; flex-wrap: wrap; color: #a3a5a8; font-size: .85rem; margin-top: .5rem;}
.ls-key i {display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: .4rem;}
.ls-cause {display: flex; gap: .9rem; align-items: baseline; flex-wrap: wrap;}
.ls-cause .r {color: #a3a5a8; font-size: 1.05rem;}
.ls-cause .n {font-size: 1.35rem; font-weight: 650;}
.ls-cause .p {margin-left: auto; font-size: 1.35rem; font-weight: 600;}
.ls-meter {height: 8px; border-radius: 4px; background: #16324f; margin: .5rem 0 .7rem 0; overflow: hidden;}
.ls-meter i {display: block; height: 100%; background: #338ced; border-radius: 4px;}
.ls-ev > div {border-top: 1px solid #2e3033; padding: .42rem 0;}
.ls-ev .n {color: #efefef; font-size: .97rem;}
.ls-ev .c {display: flex; justify-content: space-between; gap: .1rem .8rem; flex-wrap: wrap; color: #c9cbce; font-size: .92rem;}
.ls-ev .m {color: #a3a5a8;}
.ls-act {background: #16202b; border-radius: .5rem; padding: .65rem .85rem; margin-top: .7rem;}
.ls-act b {display: block; font-size: .85rem; color: #9dc8f7; font-weight: 600; margin-bottom: .1rem;}
.ls-verdict {font-size: 2.6rem; font-weight: 700; line-height: 1.1;}
.ls-note {color: #a3a5a8; font-size: .9rem;}
@media (max-width: 900px) {
  .ls-line {flex-wrap: wrap;}
  .ls-m {flex: 1 1 100%;}
  .ls-b {flex: 1 1 100%; flex-direction: row;}
  .ls-b .t {width: 90px; height: 14px; align-items: stretch;}
  .ls-b .t i {height: 100% !important; width: var(--w);}
}
</style>
"""


def page_top(title: str, lead: str) -> None:
    st.html(CSS)
    st.html(f'<div class="ls-credit">{html.escape(CREDIT)}</div>'
            f'<div class="ls-title">{html.escape(title)}</div><div class="ls-lead">{html.escape(lead)}</div>')


def tile(label: str, value: str, note: str = "", hero: bool = False) -> str:
    return (f'<div class="ls-tile{" hero" if hero else ""}"><div class="l">{html.escape(label)}</div>'
            f'<div class="v">{html.escape(value)}</div><div class="d">{html.escape(note)}</div></div>')


def tiles(*items: str) -> None:
    st.html(f'<div class="ls-tiles">{"".join(items)}</div>')


def banner(kind: str, icon: str, strong: str, rest: str = "") -> None:
    colour = {"bad": BAD, "warn": WARN, "good": GOOD}.get(kind, MUTED)
    st.html(f'<div class="ls-banner {kind}" role="status"><span class="i" style="color:{colour}">{icon}</span>'
            f'<span><b>{html.escape(strong)}</b> <span class="s">{html.escape(rest)}</span></span></div>')


def heading(title: str, note: str = "") -> None:
    st.markdown(f"**{title}**" + (f"  \n:gray[{note}]" if note else ""))


def times(minutes) -> pd.DatetimeIndex:
    """Minutes of the shift as clock times for a chart axis."""
    return pd.Timestamp("2026-01-01") + pd.to_timedelta(SHIFT_START_H * 60 + pd.Series(minutes).to_numpy(), unit="min")


def figure(height: int, clock_axis: bool = True, **layout) -> go.Figure:
    fig = go.Figure()
    axis = dict(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=MUTED, size=12),
                title=dict(font=dict(color=MUTED, size=12)), automargin=True)
    fig.update_layout(
        height=height, margin=dict(l=4, r=12, t=10, b=4), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Source Sans, Source Sans Pro, Segoe UI, sans-serif",
                                                size=13, color=MUTED),
        hoverlabel=dict(bgcolor="#26282b", bordercolor="#474747", font=dict(color=INK, size=13)),
        hovermode="x unified" if clock_axis else "closest", showlegend=False,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color="#c9cbce", size=13)),
        xaxis=dict(axis, showgrid=False), yaxis=dict(axis), bargap=0.35)
    if clock_axis:
        fig.update_xaxes(tickformat="%H:%M", hoverformat="%H:%M")
    fig.update_layout(**layout)
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, key=key, theme=None, width="stretch", config={"displayModeBar": False, "scrollZoom": False})
