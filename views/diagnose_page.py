"""Diagnose: is something wrong, what is the likely cause, and what to do about it."""
import datetime as dt
import html

import numpy as np
import pandas as pd
import streamlit as st

from core.config import BASELINE_MIN, FAULTS, NAMES, SHIFT_MIN, WINDOW_MIN, clock
from views import shift, ui

case = shift.current()
st.session_state.playing = False


def number(value: float, decimals: int) -> str:
    return "none" if np.isnan(value) else f"{value:,.{decimals}f}"


def united(text: str, unit: str) -> str:
    return text + unit if unit.startswith("%") else f"{text} {unit}"


def reading(e) -> str:
    """The signal in plain words: before, after and unit."""
    if e.key.startswith("jump_"):
        step = united(number(e.latest, e.decimals), e.unit)
        return step if abs(e.swing) < 2 else f"rose by {step} and stayed up"
    if e.key == "hot_spot":
        return f"{number(e.latest, 1)} °C warmer than the rest"
    if e.key == "slowest":
        return f"{number(e.latest, 1)}%" if e.latest < 0 else "no machine slower"
    if e.key == "vib_trend":
        return f"{e.latest:+.1f}% within the hour"
    if e.key.startswith("trend_"):
        return f"{number(e.base, e.decimals)} then {united(number(e.latest, e.decimals), e.unit)}"
    before, after = number(e.base, e.decimals), number(e.latest, e.decimals)
    return f"still {united(after, e.unit)}" if before == after else f"{before} to {united(after, e.unit)}"


def strength(e) -> str:
    size = abs(e.swing)
    if size < 2:
        return "within normal"
    return f"{size:.0f}× its normal variation" if size < 99.5 else "far outside normal"


def evidence_table(cause) -> str:
    rows = "".join(f'<div><div class="n">{html.escape(e.label)}</div><div class="c"><span>{html.escape(reading(e))}</span>'
                   f'<span class="m">{strength(e)}</span></div></div>' for e in cause.evidence)
    return f'<div class="ls-ev">{rows}</div>'


def percent(share: float) -> str:
    return f"{share:.0%}" if share >= 0.01 else "&lt;1%"  # goes into HTML


def cause_card(cause, rank: int) -> None:
    unlikely = '<div class="ls-note"><b>Unlikely here.</b> Listed so you can rule it out.</div>' if cause.share < 0.05 else ""
    with st.container(border=True, height="stretch"):
        st.html(f'<div class="ls-cause"><span class="r">{rank}</span><span class="n">{html.escape(cause.name)}</span>'
                f'<span class="p">{percent(cause.share)}</span></div>'
                f'<div class="ls-meter" role="img" aria-label="{percent(cause.share)} of the model\'s votes">'
                f'<i style="width:{100 * cause.share:.0f}%"></i></div>'
                f'{unlikely}<div class="ls-note" style="margin-bottom:.5rem">Typical pattern: {html.escape(cause.pattern)}</div>'
                f'{evidence_table(cause)}'
                f'<div class="ls-act"><b>What to do</b>{html.escape(cause.action)}</div>')


def series(log: pd.DataFrame, key: str) -> tuple[str, pd.Series, str]:
    """The minute-by-minute record behind a signal: title, values, unit."""
    def smooth(s, w=10):
        return s.rolling(w, min_periods=max(w // 2, 1)).mean()

    if key.split("_")[-1] in ("dent", "contam", "print"):
        kind = key.split("_")[-1]
        names = {"dent": "Dents", "contam": "Contamination", "print": "Print defects"}
        seen = log["inspected"].rolling(15, min_periods=8).sum()
        rate = 1000 * log[f"rej_{kind}"].rolling(15, min_periods=8).sum() / seen.where(seen >= 8000)
        return names[kind], rate, "per 1,000 cans"
    if key.startswith("air"):
        return "Air pressure", smooth(log["air_bar"], 5), "bar"
    if key == "bath_c":
        return "Wash bath temperature", smooth(log["bath_c"], 5), "°C"
    if key.startswith("buffer_"):
        from core.config import BUFFERS
        return f"Buffer, {BUFFERS[int(key[-1]) - 1][0]}", smooth(log[key], 5), "% full"
    if key == "other_stops":
        total = sum(log[f"{m}_stops"] for m in NAMES if m != "Packing")
        return "Stops on all machines except Packing", total.rolling(60, min_periods=30).mean() * 60, "per hour"
    if key == "hot_spot":
        rise = {m: log[f"{m}_temp"].iloc[-WINDOW_MIN:].median() - log[f"{m}_temp"].iloc[:BASELINE_MIN].median() for m in NAMES}
        key = max(rise, key=rise.get) + "_temp"
    if key == "slowest":
        drop = {m: log[f"{m}_speed"].iloc[-WINDOW_MIN:].median() / log[f"{m}_speed"].iloc[:BASELINE_MIN].median() for m in NAMES}
        key = min(drop, key=drop.get) + "_speed"
    if key == "vib_trend":
        key = "Forming_vib"
    m, var = key.split("_")
    if var == "vib":
        return f"{m} vibration", smooth(log[key].where(log[f"{m}_run"] > 0.9), 10), "mm/s"
    if var == "temp":
        return f"{m} motor temperature", smooth(log[key], 5), "°C"
    if var == "speed":
        return f"{m} running speed", smooth(log[key], 10), "cans/min"
    if var in ("stops", "stop"):
        return f"{m} time stopped", 100 * log[f"{m}_stop"].rolling(30, min_periods=15).mean(), "% of time"
    words = {"starved": "waiting for metal" if m == "Forming" else "waiting for cans", "blocked": "blocked"}[var]
    return f"{m} {words}", 100 * log[key].rolling(30, min_periods=15).mean(), "% of time"


def evidence_chart(log: pd.DataFrame, now: int, key: str):
    title, values, unit = series(log.iloc[:now], key)
    fig = ui.figure(190)
    x = ui.times(log["minute"].iloc[:now])
    usual = values.iloc[:BASELINE_MIN]
    low, high = usual.quantile(0.05), usual.quantile(0.95)
    fig.add_hrect(y0=low, y1=high, fillcolor="rgba(163,165,168,0.16)", line_width=0, layer="below")
    fig.add_vrect(x0=ui.times([now - WINDOW_MIN])[0], x1=ui.times([now])[0], fillcolor="rgba(51,140,237,0.10)",
                  line_width=0, layer="below")
    fig.add_scatter(x=x, y=values, mode="lines", line=dict(color=ui.BLUE, width=2),
                    hovertemplate="%{y:,.2f} " + unit + "<extra></extra>")
    fig.update_yaxes(nticks=4)
    return title, unit, fig


ui.page_top("Diagnose", "Compares the latest hour with the first two hours of the shift, then ranks the likely causes.")


def moved():
    st.session_state.now = shift.to_minute(st.session_state.look)


shift.show_time("look")
st.slider("Look at the hour before", shift.to_time(shift.FIRST_LOOK), shift.to_time(SHIFT_MIN), key="look",
          step=dt.timedelta(minutes=5), format="HH:mm", on_change=moved)
now = shift.now_minute()
log, _, truth = shift.run_shift(**case)
d = shift.diagnosis(**case, now=now)

if d.problem:
    ui.banner("bad", "▲", "Problem spotted.", f"{clock(now - WINDOW_MIN)} to {clock(now)} does not look like a healthy line.")
else:
    ui.banner("", "●", "No clear problem.", f"{clock(now - WINDOW_MIN)} to {clock(now)} is within what a healthy line does. "
              "The causes below are only a first guess.")

st.html('<div style="height:.2rem"></div>')
first, second, third = st.columns([1.25, 1, 1], gap="medium")
for column, cause, rank in zip((first, second, third), d.causes, (1, 2, 3)):
    with column:
        cause_card(cause, rank)
st.caption("The percentage is the share of the model's 400 decision trees that point to that cause, weighted by how sure "
           "each tree is. Normal variation is how much a signal moves on healthy shifts.")

ui.heading(f"Signals behind \"{d.causes[0].name}\"",
           "Grey band: normal range in the first two hours. Blue band: the latest hour.")
for column, e in zip(st.columns(max(len(d.causes[0].evidence), 1), gap="medium"), d.causes[0].evidence):
    title, unit, fig = evidence_chart(log, now, e.key)
    with column.container(border=True):
        ui.heading(title, unit)
        ui.show(fig, f"ev_{e.key}")


def reveal():
    st.session_state.revealed = True


st.button("Reveal what was really wrong", on_click=reveal, icon=":material/visibility:",
          disabled=st.session_state.get("revealed", False))
if st.session_state.get("revealed"):
    if truth["fault"] is None:
        text = "Nothing. This was a healthy shift."
        right = not d.problem
    else:
        where = f" on {truth['machine']}" if truth.get("machine") else ""
        text = f"{FAULTS[truth['fault']]['name']}{where}, starting at {clock(truth['onset'])}."
        right = d.causes[0].key == truth["fault"]
        if truth["onset"] >= now:
            text += " It had not started yet at the time you are looking at."
            right = not d.problem
    if right:
        ui.banner("good", "✔", text, "The diagnosis was right.")
    elif truth["fault"] in [c.key for c in d.causes]:
        ui.banner("warn", "▲", text, "The model had it in its top three, but not first.")
    else:
        ui.banner("bad", "✖", text, "The diagnosis was wrong.")

with st.expander("See every signal the model compared"):
    from core.features import SIGNALS

    t = d.table
    st.dataframe(pd.DataFrame({
        "Signal": [SIGNALS[k].label for k in t.index], "First two hours": t["base"].round(2).to_numpy(),
        "Latest hour": t["latest"].round(2).to_numpy(), "Unit": [SIGNALS[k].unit for k in t.index],
        "Times its normal variation": t["swing"].round(1).to_numpy(),
    }), hide_index=True, height=360)
st.caption("This page looks at the shift set up on the Line page. Change the fault or the time there or here.")
