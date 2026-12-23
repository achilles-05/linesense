"""Line: a simulated can line with live OEE, downtime, buffers and rejects."""
import datetime as dt
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import metrics
from core.config import BASELINE_MIN, BUFFERS, FAULTS, NAMES, REJECT_LABELS, REJECT_TYPES, SHIFT_MIN, clock
from views import shift, ui

STEP = 5
ENOUGH_CANS = 8000  # below this a reject rate is mostly chance, so the chart leaves a gap
PAGE = "views/diagnose_page.py"
STATE_LOOK = {"Running": ("●", ui.MUTED), "Stopped": ("■", ui.BAD), "Starved": ("◌", ui.WARN), "Blocked": ("▣", ui.WARN)}
STATE_WORDS = {"Running": "Running", "Stopped": "Stopped", "Starved": "Waiting for cans", "Blocked": "Next buffer full"}

shift.current()


def new_shift():
    shift.start(st.session_state.choice, st.session_state.level)
    st.session_state.playing = False


def line_diagram(log: pd.DataFrame, now: int, neck: str) -> str:
    """Machines in order, how each spent the last hour, and how full the buffers between them are."""
    last, hour = log.iloc[now - 1], log.iloc[now - 60:now]
    parts = []
    if neck == metrics.SUPPLY:
        parts.append('<div class="ls-m neck" style="flex:0 0 120px"><div class="n">Metal feed</div>'
                     '<div class="s">Running short</div><span class="tag">Bottleneck now</span></div>')
    for i, m in enumerate(NAMES):
        state = last[f"{m}_state"]
        icon, colour = STATE_LOOK[state]
        words = "Waiting for metal" if (m == "Forming" and state == "Starved") else STATE_WORDS[state]
        run, stop = hour[f"{m}_run"].mean(), hour[f"{m}_stop"].mean()
        wait = max(1 - run - stop, 0)
        tag = '<span class="tag">Bottleneck now</span>' if m == neck else ""
        parts.append(
            f'<div class="ls-m{" neck" if m == neck else ""}"><div class="n">{m}</div>'
            f'<div class="s"><span style="color:{colour}">{icon}</span> {html.escape(words)}</div>'
            f'<div class="ls-use" role="img" aria-label="Last hour: running {run:.0%}, stopped {stop:.0%}, waiting {wait:.0%}">'
            f'<i style="width:{100 * run:.1f}%;background:#6b6e73"></i><i style="width:{100 * stop:.1f}%;background:{ui.BAD}"></i>'
            f'<i style="width:{100 * wait:.1f}%;background:{ui.WARN}"></i></div>'
            f'<div class="p">Ran {run:.0%} of the last hour</div>{tag}</div>')
        if i < len(BUFFERS):
            level = last[f"buffer_{i + 1}"]
            parts.append(f'<div class="ls-b" title="Buffer, {BUFFERS[i][0]}"><div class="t">'
                         f'<i style="height:{level:.0f}%;--w:{level:.0f}%"></i></div>{level:.0f}% full</div>')
    key = (f'<div class="ls-key"><span><i style="background:#6b6e73"></i>Running</span>'
           f'<span><i style="background:{ui.BAD}"></i>Stopped</span>'
           f'<span><i style="background:{ui.WARN}"></i>Waiting on a neighbour</span></div>')
    return f'<div class="ls-line">{"".join(parts)}</div>{key}'


def oee_chart(over: pd.DataFrame, now: int, base: float) -> go.Figure:
    d = over[over["minute"] < now]
    fig = ui.figure(270)
    fig.add_scatter(x=ui.times(d["minute"]), y=100 * d["oee"], mode="lines", line=dict(color=ui.BLUE, width=2),
                    customdata=100 * d[["availability", "performance", "quality"]],
                    hovertemplate="OEE %{y:.0f}%<br>Availability %{customdata[0]:.0f}%<br>"
                                  "Performance %{customdata[1]:.0f}%<br>Quality %{customdata[2]:.1f}%<extra></extra>")
    fig.add_scatter(x=[ui.times([now - 1])[0]], y=[100 * d["oee"].iloc[-1]], mode="markers", hoverinfo="skip",
                    marker=dict(color=ui.BLUE, size=10, line=dict(color=ui.CARD, width=2)))
    fig.add_hline(y=100 * base, line=dict(color=ui.MUTED, width=1.5, dash="6px,4px"))
    low = min(40, 100 * d["oee"].min() - 5)
    fig.update_yaxes(range=[low, 100], ticksuffix="%", nticks=5)
    fig.update_xaxes(range=list(ui.times([60, SHIFT_MIN])))
    return fig


def pareto_chart(p: pd.DataFrame) -> go.Figure:
    fig = ui.figure(270, clock_axis=False)
    names = [f"{c}, {m:.0f} min" for c, m in zip(p["cause"], p["minutes"])]
    fig.add_bar(y=names, x=p["share"], orientation="h", width=0.55, marker=dict(color=ui.BLUE, cornerradius=4),
                customdata=p[["cause", "minutes", "count"]], name="Share of downtime",
                hovertemplate="%{customdata[0]}<br>%{customdata[1]:.1f} min in %{customdata[2]:.0f} stops<br>"
                              "%{x:.0f}% of downtime<extra></extra>")
    fig.add_scatter(y=names, x=p["running"], mode="lines+markers", name="Running total",
                    line=dict(color=ui.MUTED, width=1.5), marker=dict(size=7, color=ui.MUTED),
                    hovertemplate="Running total to here: %{x:.0f}%<extra></extra>")
    fig.update_xaxes(range=[0, 108], ticksuffix="%", showgrid=True, tickvals=[0, 25, 50, 75, 100])
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color="#c9cbce", size=12))
    fig.update_layout(showlegend=True)
    return fig


def buffer_chart(log: pd.DataFrame, now: int) -> go.Figure:
    from plotly.subplots import make_subplots

    grid = make_subplots(rows=len(BUFFERS), cols=1, shared_xaxes=True, vertical_spacing=0.05)
    fig = ui.figure(270)
    grid.update_layout(fig.layout)
    d = log.iloc[:now]
    for j, (name, _) in enumerate(BUFFERS, start=1):
        level = d[f"buffer_{j}"].rolling(5, min_periods=1).mean()
        grid.add_scatter(x=ui.times(d["minute"]), y=level, row=j, col=1, mode="lines", fill="tozeroy",
                         line=dict(color=ui.BLUE, width=1.5), fillcolor="rgba(51,140,237,0.18)", name=name,
                         hovertemplate="%{y:.0f}% full<extra></extra>")
        grid.update_yaxes(row=j, col=1, range=[0, 105], tickvals=[0, 100], ticksuffix="%", gridcolor=ui.GRID,
                          zeroline=False, tickfont=dict(color=ui.MUTED, size=10))
        grid.add_annotation(text=name, xref="x domain" if j == 1 else f"x{j} domain", yref="y domain" if j == 1 else f"y{j} domain",
                            x=0.005, y=0.97, showarrow=False, xanchor="left", yanchor="top",
                            font=dict(color=ui.INK, size=12), bgcolor="rgba(16,17,18,0.65)")
    grid.update_xaxes(range=list(ui.times([0, SHIFT_MIN])), tickformat="%H:%M", hoverformat="%H:%M", showgrid=False,
                      linecolor=ui.AXIS, tickfont=dict(color=ui.MUTED, size=12))
    grid.update_layout(hovermode="x", margin=dict(b=28))
    return grid


def reject_chart(log: pd.DataFrame, now: int) -> go.Figure:
    d = log.iloc[:now]
    seen = d["inspected"].rolling(15, min_periods=10).sum()
    fig = ui.figure(270, showlegend=True)
    for k in REJECT_TYPES:
        rate = 1000 * d[f"rej_{k}"].rolling(15, min_periods=10).sum() / seen.where(seen >= ENOUGH_CANS)
        fig.add_scatter(x=ui.times(d["minute"]), y=rate, mode="lines", name=REJECT_LABELS[k],
                        line=dict(color=ui.REJECT_COLOURS[k], width=2), hovertemplate=f"{REJECT_LABELS[k]} %{{y:.1f}}<extra></extra>")
    fig.update_yaxes(rangemode="tozero", nticks=5)
    fig.update_xaxes(range=list(ui.times([0, SHIFT_MIN])))
    return fig


ui.page_top("Can line", "A simulated line of five machines. Pick what goes wrong, then watch the numbers react.")

# Streamlit forgets a control's value when you leave its page, so put back what the current shift was made with.
st.session_state.setdefault("choice", st.session_state.shift_label)
st.session_state.setdefault("level", st.session_state.shift_level)
with st.container(horizontal=True, vertical_alignment="bottom"):
    st.selectbox("What happens on this shift", shift.CHOICES, key="choice", on_change=new_shift, width=290)
    st.segmented_control("How bad", list(shift.LEVELS), key="level", on_change=new_shift, required=True,
                         disabled=st.session_state.shift_label in (shift.HEALTHY, shift.SURPRISE))
    st.button("New random shift", on_click=new_shift, icon=":material/refresh:")


def board():
    if st.session_state.pop("switched", False):
        st.rerun()  # a full run, so the timer below starts or stops
    case = shift.current()
    log, stops, _ = shift.run_shift(**case)
    if st.session_state.get("playing"):
        st.session_state.now = min(st.session_state.now + STEP, SHIFT_MIN)
        if st.session_state.now >= SHIFT_MIN:
            st.session_state.playing = False
            st.rerun()  # a full run, which also switches the timer off
    shift.show_time("clock")

    def moved():
        st.session_state.now = shift.to_minute(st.session_state.clock)

    def toggle():
        st.session_state.playing = not st.session_state.get("playing", False)
        st.session_state.switched = True
        if st.session_state.playing and st.session_state.now >= SHIFT_MIN:
            st.session_state.now = shift.FIRST_LOOK

    with st.container(horizontal=True, vertical_alignment="bottom"):
        playing = st.session_state.get("playing", False)
        st.button("Pause" if playing else "Play the shift", on_click=toggle, type="primary",
                  icon=":material/pause:" if playing else ":material/play_arrow:")
        st.slider("Time of day", shift.to_time(shift.FIRST_LOOK), shift.to_time(SHIFT_MIN), key="clock",
                  step=dt.timedelta(minutes=STEP), format="HH:mm", on_change=moved)
    now = int(st.session_state.now)

    scan = shift.alarms(**case)
    seen = scan[scan["minute"] <= now]
    limit = shift.diagnoser().alarm_limit
    hits = seen[seen["alarm"] > limit]
    if len(hits) and seen["alarm"].iloc[-1] > limit:
        ui.banner("bad", "▲", f"Problem spotted at {clock(hits['minute'].iloc[0])}.",
                  "The last hour no longer looks like a healthy line. Open Diagnose for the likely cause.")
        st.page_link(PAGE, label="Open Diagnose", icon=":material/troubleshoot:")
    elif len(hits):
        ui.banner("warn", "▲", f"Something looked wrong at {clock(hits['minute'].iloc[0])}, but it has settled.", "Keep an eye on it.")
    else:
        ui.banner("", "●", "No problem spotted.", f"The hour up to {clock(now)} looks like a healthy line.")

    hour, base = log.iloc[now - 60:now], log.iloc[:BASELINE_MIN]
    a, b = metrics.oee(hour), metrics.oee(base)
    neck, _ = metrics.bottleneck(hour)
    bad = 1000 * hour[metrics.REJ].to_numpy().sum() / max(hour["inspected"].sum(), 1)
    bad0 = 1000 * base[metrics.REJ].to_numpy().sum() / max(base["inspected"].sum(), 1)
    ui.tiles(
        ui.tile("OEE, last hour", f"{a['oee']:.0%}", f"was {b['oee']:.0%} in the first two hours", hero=True),
        ui.tile("Availability", f"{a['availability']:.0%}", f"was {b['availability']:.0%}"),
        ui.tile("Performance", f"{a['performance']:.0%}", f"was {b['performance']:.0%}"),
        ui.tile("Quality", f"{a['quality']:.1%}", f"was {b['quality']:.1%}"),
        ui.tile("Rejects per 1,000 cans", f"{bad:.1f}", f"was {bad0:.1f}"),
        ui.tile("Cans packed so far", f"{log['Packing_cans'].iloc[:now].sum():,.0f}", f"since {clock(0)}"),
    )
    st.html(line_diagram(log, now, neck))

    over = metrics.oee_over_time(log)
    table = metrics.pareto(stops, 0, now)
    left, right = st.columns(2, gap="medium")
    with left.container(border=True):
        ui.heading("OEE over time", f"Each point covers the hour before it. Dashed line: first two hours, {b['oee']:.0%}")
        ui.show(oee_chart(over, now, b["oee"]), "oee")
    with right.container(border=True):
        ui.heading("What has cost the most downtime", f"Share of all stopped time since {clock(0)}")
        ui.show(pareto_chart(table), "pareto")
    left, right = st.columns(2, gap="medium")
    with left.container(border=True):
        ui.heading("Buffers between machines", "Full means the next machine is falling behind")
        ui.show(buffer_chart(log, now), "buffers")
    with right.container(border=True):
        ui.heading("Rejects by type", "Per 1,000 cans, 15-minute average")
        ui.show(reject_chart(log, now), "rejects")
    with st.expander("See the numbers behind the charts"):
        if st.session_state.get("playing"):
            st.caption("Pause the shift to see the numbers.")
        else:
            numbers(log, stops, over, now)


def numbers(log: pd.DataFrame, stops: pd.DataFrame, over: pd.DataFrame, now: int) -> None:
    t1, t2, t3 = st.tabs(["OEE", "Downtime", "Minute log"])
    show = over[(over["minute"] < now) & (over["minute"] % 15 == 14)]
    t1.dataframe(pd.DataFrame({"Time": [clock(m + 1) for m in show["minute"]],
                               **{c.capitalize() if c != "oee" else "OEE": (100 * show[c]).round(1)
                                  for c in ("oee", "availability", "performance", "quality")}}), hide_index=True)
    p = metrics.pareto(stops, 0, now, top=20)
    t2.dataframe(p.rename(columns={"cause": "Cause", "minutes": "Minutes", "count": "Stops", "share": "Share %",
                                   "running": "Running total %"}).round(1), hide_index=True)
    t3.dataframe(log.iloc[:now].round(2), hide_index=True, height=320)


st.fragment(board, run_every=1.2 if st.session_state.get("playing") else None)()

with st.expander("How the numbers are worked out"):
    st.markdown(
        "- **OEE = Availability × Performance × Quality**, measured at Printing, the slowest machine by design.\n"
        "- **Availability**: share of the hour Printing was running. **Performance**: cans printed against a rated "
        "2,100 cans a minute. **Quality**: share of inspected cans that passed.\n"
        "- **Bottleneck**: the machine that spent the least time waiting on its neighbours in the last hour. If Forming "
        "had no metal for more than 15% of the hour, the metal feed is the bottleneck.\n"
        "- **Downtime** counts stops only. Waiting on another machine is a knock-on effect, so it is left out.\n"
        "- The line is a computer model built with SimPy. Its speeds, stop rates and faults are my own assumptions, not plant data.")
