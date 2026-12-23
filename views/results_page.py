"""Results: test scores, limits and method."""
import json

import numpy as np
import pandas as pd
import streamlit as st

from core.config import FAULT_KEYS, FAULTS
from views import ui

RESULTS = ui.ROOT / "results"
KINDS = {"good": "Good bottle", "broken_large": "Large break", "broken_small": "Small break", "contamination": "Contamination"}


@st.cache_data
def load(path: str) -> dict:
    return json.loads((ui.ROOT / path).read_text(encoding="utf-8"))


@st.cache_data
def bottle_scores() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "bottle_scores.csv")


def blind_rounds() -> list[dict]:
    return [load(str(p.relative_to(ui.ROOT))) for p in sorted(RESULTS.glob("blind_round_*/scores.json"))]


def score_chart(t: pd.DataFrame):
    """Every test photo as a dot, one row per kind, against the reject limit."""
    fig = ui.figure(290, clock_axis=False)
    rng = np.random.default_rng(0)
    for i, (key, name) in enumerate(KINDS.items()):
        g = t[t.label == key]
        fig.add_scatter(x=g.over_limit, y=i + rng.uniform(-0.2, 0.2, len(g)), mode="markers", name=name,
                        marker=dict(size=9, color=ui.MUTED if key == "good" else ui.BLUE, line=dict(color=ui.CARD, width=2)),
                        customdata=np.stack([g.photo, np.where(g.reject, "rejected", "passed")], axis=1),
                        hovertemplate="%{customdata[0]}<br>%{x:.2f}× the limit, %{customdata[1]}<extra></extra>")
    fig.add_vline(x=1, line=dict(color="#c9cbce", width=1.5, dash="6px,4px"),
                  annotation=dict(text="Reject limit", font=dict(color="#c9cbce", size=12)), annotation_position="top right")
    for i, key in enumerate(KINDS):
        missed = t[(t.label == key) & (key != "good") & ~t.reject.astype(bool)]
        if len(missed):
            fig.add_annotation(x=missed.over_limit.min() - 0.03, y=i, text=f"{len(missed)} missed", showarrow=False,
                               xanchor="right", font=dict(color=ui.INK, size=13))
    fig.update_yaxes(tickvals=list(range(len(KINDS))), ticktext=list(KINDS.values()), showgrid=False, autorange="reversed",
                     tickfont=dict(color="#c9cbce", size=13))
    fig.update_xaxes(title_text="Score as a multiple of the limit", showgrid=True, ticksuffix="×", rangemode="tozero")
    return fig


def confusion_chart(scores: dict):
    names = [FAULTS[k]["name"] for k in FAULT_KEYS]
    z = np.array(scores["confusion"]["rows_true_columns_guess"])
    fig = ui.figure(470, clock_axis=False)
    fig.add_heatmap(z=z, x=names, y=names, xgap=2, ygap=2, showscale=False, zmin=0, zmax=z.max(),
                    colorscale=[[0, "#1c1d20"], [0.05, "#0e3d7e"], [0.5, "#2370cd"], [1, "#6aabf1"]],
                    hovertemplate="Really: %{y}<br>Model said: %{x}<br>%{z} shifts<extra></extra>")
    for i in range(len(names)):
        for j in range(len(names)):
            if z[i, j]:
                fig.add_annotation(x=names[j], y=names[i], text=str(z[i, j]), showarrow=False,
                                   font=dict(size=14, color="#0b0b0b" if z[i, j] > 0.7 * z.max() else "#ffffff"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color="#c9cbce", size=12),
                     title=dict(text="What was really wrong", standoff=14))
    fig.update_xaxes(side="top", tickangle=-35, tickfont=dict(color="#c9cbce", size=12), title_text="What the model said first")
    return fig


def split_chart(parts: dict, order: list[str]):
    fig = ui.figure(190, clock_axis=False)
    names = [o for o in order if o in parts]
    share = [100 * parts[o]["top1"] / parts[o]["shifts"] for o in names]
    fig.add_bar(y=[n.capitalize() for n in names], x=share, orientation="h", width=0.5,
                marker=dict(color=ui.BLUE, cornerradius=4), text=[f"{s:.0f}%" for s in share], textposition="outside",
                cliponaxis=False, textfont=dict(color=ui.INK, size=13),
                customdata=[[parts[o]["top1"], parts[o]["shifts"]] for o in names],
                hovertemplate="%{y}: %{customdata[0]} of %{customdata[1]} right first time<extra></extra>")
    fig.update_xaxes(range=[0, 112], tickvals=[0, 50, 100], ticksuffix="%", showgrid=True)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color="#c9cbce", size=13))
    return fig


def span(pair) -> str:
    return f"{pair[0]:.0%} to {pair[1]:.0%}"


ui.page_top("Results", "What was tested, how it scored, and where it falls short.")
b, meta = load("results/bottle_results.json"), load("models/bottle_meta.json")
rounds = blind_rounds()
s, trained = rounds[-1], load("models/diagnosis_meta.json")

st.subheader("Bottle inspector")
st.markdown(f"Tested once on {b['good_photos'] + b['defective_photos']} photos the model had never seen.")
ui.tiles(
    ui.tile("Defects caught", f"{b['caught']} of {b['defective_photos']}", f"likely range {span(b['caught_range'])}", hero=True),
    ui.tile("Good bottles wrongly rejected", f"{b['false_rejects']} of {b['good_photos']}",
            f"likely range {span(b['false_reject_range'])}", hero=True),
    ui.tile("Marked the right spot", f"{b['hot_spot_on_defect']} of {b['defective_photos']}", "oddest point falls on the defect"),
    ui.tile("Time per photo", f"{b['median_seconds']:.2f} s", "on a laptop processor"),
)
st.info("Only 20 of the test bottles are good, so a single false reject already counts as 5%. This test is far too small to "
        "promise a false-reject rate for a factory.", icon=":material/info:")
left, right = st.columns([1.7, 1], gap="medium")
with left.container(border=True):
    ui.heading("Every test photo against the limit", "One dot per photo. Right of the line means rejected.")
    ui.show(score_chart(bottle_scores()), "scores")
with right.container(border=True):
    ui.heading("By type of defect")
    st.dataframe(pd.DataFrame([{"Defect": KINDS[k], "Caught": f"{v['caught']} of {v['photos']}",
                                "Right spot": f"{v['hot_spot_on_defect']} of {v['photos']}"} for k, v in b["by_defect"].items()]),
                 hide_index=True)
    if b["misses"]:
        st.markdown("**Missed:** " + ", ".join(f"`{m}`" for m in b["misses"]))
    else:
        st.markdown("**Missed:** none.")
    st.markdown("**Good bottles rejected:** " + (", ".join(f"`{m}`" for m in b["false_reject_photos"]) or "none."))
    st.caption("Photo names are from the dataset, so anyone can check them.")
if b["misses"]:
    near = bottle_scores().query("label != 'good' and not reject").over_limit
    st.markdown(
        f"**Why {len(near)} were missed.** They scored {near.min():.2f} to {near.max():.2f} times the limit, so only just under it. One "
        f"unusual bottle among the {meta['held_back_images']} good ones had pushed the limit up. Every defective photo still scored "
        "higher than every good test photo, so a lower limit would have caught them. I left the limit alone: moving it after seeing "
        "the test would make the score meaningless.")

st.subheader("Root-cause finder")
st.markdown(f"Tested once on {s['fault_shifts']} new simulated shifts. Their seeds were drawn at random after training, and the "
            "answers were kept in a separate file until the model had written down its guesses.")
ui.tiles(
    ui.tile("Right first time", f"{s['top1']}%", f"likely range {span(s['top1_range'])}", hero=True),
    ui.tile("Right answer in the top three", f"{s['top3']}%", f"likely range {span(s['top3_range'])}", hero=True),
    ui.tile("Random guessing", "12.5%", "one in eight faults"),
    ui.tile("Faults that raised the alarm", f"{s['spotted']} of {s['fault_shifts']}", "at the moment of the test"),
    ui.tile("Healthy shifts with a false alarm", f"{s['healthy_false_alarms']} of {s['healthy_shifts']}", "watched for a whole shift"),
)
left, right = st.columns([1.7, 1], gap="medium")
with left.container(border=True):
    ui.heading("Which faults get mixed up", "Numbers on the diagonal are right answers")
    ui.show(confusion_chart(s), "confusion")
with right:
    with st.container(border=True):
        ui.heading("Right first time, by how bad the fault is")
        ui.show(split_chart(s["by_severity"], ["mild", "medium", "severe"]), "by_severity")
    with st.container(border=True):
        ui.heading("Right first time, by how long ago it began")
        ui.show(split_chart(s["by_age"], ["under 1 h", "1 to 2 h", "over 2 h"]), "by_age")
notes = RESULTS / f"blind_round_{s['round']}" / "mixups.md"
if notes.exists():
    st.markdown(notes.read_text(encoding="utf-8"))

st.subheader("Limits")
st.markdown(
    "- **The line is simulated.** I wrote both the faults and the test, so the diagnosis score shows that the method works on my "
    "model of a line. It does not predict the score in a real plant, where signals are messier and faults overlap.\n"
    "- **One fault at a time.** Every faulty shift has exactly one of eight known faults. Two at once, or a ninth kind, would confuse it.\n"
    "- **It needs a healthy start.** The first two hours of the shift are the yardstick. A fault that is there from the first minute "
    "would look normal.\n"
    "- **Mild and new faults are hard.** See the two charts above.\n"
    "- **The bottle model knows one bottle.** One product, one camera angle, one lighting setup, 83 test photos.\n"
    "- **It advises, it does not act.** An operator should check the evidence before stopping a machine.")

st.subheader("Method")
st.markdown(
    f"**Bottle inspector.** PatchCore from anomalib, with a {meta['backbone'].replace('resnet', 'ResNet-')} network. It learned from {meta['fit_images']} good "
    f"bottles. Another {meta['held_back_images']} good bottles set the limit: reject anything that looks stranger than all of them. "
    "The 83 test photos were then scored once, with the same code this app runs.\n\n"
    f"**Can line.** A SimPy model of five machines and four buffers with random stoppages, sensor noise, everyday disturbances and "
    "eight faults of varying strength.\n\n"
    f"**Root-cause finder.** {trained['signals']} signals compare the latest hour with the first two hours. A random forest of "
    f"{trained['trees']} trees, trained on {trained['training_fault_shifts']:,} faulty shifts, ranks the causes. A second forest, "
    f"which also saw {trained['training_healthy_shifts']:,} healthy shifts, decides whether to raise the alarm. "
    f"In cross-validation on the training shifts the first scored {trained['cross_validated_top1']:.0%} right first time.")
st.caption("Bottle photos: MVTec AD dataset. P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, \"MVTec AD: A Comprehensive "
           "Real-World Dataset for Unsupervised Anomaly Detection\", CVPR 2019. Licence CC BY-NC-SA 4.0, non-commercial use only.")
