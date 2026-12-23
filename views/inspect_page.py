"""Inspect: one bottle photo in, pass or reject out, with the odd spots marked."""
import io
import json

import streamlit as st
from PIL import Image

from core.inspector import Inspector, load_square, overlay
from views import ui

LABELS = {"good": "good", "broken_large": "large break", "broken_small": "small break", "contamination": "contamination"}


@st.cache_resource(show_spinner="Loading the bottle model")
def inspector() -> Inspector:
    return Inspector(ui.ROOT / "models")


@st.cache_resource(max_entries=40, show_spinner="Checking the bottle")  # not cache_data: see views/shift.py
def check(data: bytes):
    return inspector().inspect(Image.open(io.BytesIO(data)))


@st.cache_data
def samples() -> dict[str, tuple[str, bytes]]:
    """Name shown to the visitor, dataset label, and the photo itself."""
    found, count = {}, {}
    misses = json.loads((ui.ROOT / "results" / "bottle_results.json").read_text(encoding="utf-8"))["misses"]
    order = list(LABELS)
    files = sorted((ui.ROOT / "samples").glob("*.png"), key=lambda p: (order.index(p.stem.rsplit("_", 1)[0]), p.stem))
    for path in files:
        label, number = path.stem.rsplit("_", 1)
        if f"{label}/{number}.png" in misses:
            found["One it gets wrong"] = (label, path.read_bytes())
            continue
        count[label] = count.get(label, 0) + 1
        found[f"{LABELS[label].capitalize()} {count[label]}"] = (label, path.read_bytes())
    return found


ui.page_top("Bottle inspector", "Looks at a photo taken straight down into a bottle's mouth and marks anything a good bottle does not have.")

pick, view = st.columns([1, 2.3], gap="large")
data = label = None
with pick:
    source = st.segmented_control("Photo", ["Sample bottles", "My own photo"], default="Sample bottles", key="source", required=True)
    if source == "My own photo":
        upload = st.file_uploader("Bottle photo", type=["png", "jpg", "jpeg", "webp", "bmp"], key="upload")
        st.caption("Works only for photos like the samples: one bottle, taken from straight above on a white background.")
        data = upload.getvalue() if upload else None
    else:
        options = samples()
        start = next(n for n in options if n.startswith("Large"))
        name = st.pills("Pick a bottle", list(options), default=start, key="sample", required=True, wrap=True)
        label, data = options[name]
        st.caption(f"The dataset labels this bottle: **{LABELS[label]}**. The model is not told.")
    st.caption("Sample photos: MVTec AD dataset, Bergmann et al., CVPR 2019, CC BY-NC-SA 4.0.")

with view:
    verdict = None
    if data is None:
        ui.banner("", "●", "Waiting for a photo.", "Pick a sample or upload one.")
    else:
        try:
            verdict = check(data)
        except (OSError, ValueError, Image.DecompressionBombError):
            ui.banner("bad", "✖", "That file could not be read as a photo.", "Try a PNG or JPG.")
    if verdict is not None:
        colour, icon, word = (ui.BAD, "✖", "Reject") if verdict.reject else (ui.GOOD, "✔", "Pass")
        top = max(2.5, verdict.ratio * 1.05)
        st.html(
            f'<div class="ls-tiles" style="grid-template-columns:repeat(auto-fit,minmax(210px,1fr))">'
            f'<div class="ls-tile"><div class="l">Verdict</div><div class="ls-verdict">'
            f'<span style="color:{colour}">{icon}</span> {word}</div></div>'
            f'<div class="ls-tile"><div class="l">How strange the oddest spot looks</div>'
            f'<div class="v">{verdict.ratio:.2f}× the limit</div>'
            f'<div style="position:relative;height:8px;border-radius:4px;background:#2a2c2f;margin-top:.45rem">'
            f'<div style="width:{100 * min(verdict.ratio / top, 1):.1f}%;height:100%;border-radius:4px;background:{ui.BLUE}"></div>'
            f'<div title="Limit" style="position:absolute;left:{100 / top:.1f}%;top:-4px;width:2px;height:16px;background:#efefef"></div></div>'
            f'<div class="d" style="margin-top:.35rem">White mark: the limit, set by 40 good bottles</div></div>'
            f'<div class="ls-tile"><div class="l">Time to check</div><div class="v">{verdict.seconds:.2f} s</div>'
            f'<div class="d">no graphics card used</div></div></div>')
        if verdict.wrong_view:
            ui.banner("warn", "▲", "This does not look like the view the model learned.",
                      "It only knows bottles photographed from straight above, so ignore the verdict.")
        photo = Image.open(io.BytesIO(data))
        a, b = st.columns(2, gap="medium")
        with a:
            st.image(load_square(photo).resize((640, 640)), caption="Photo", width="stretch")
        with b:
            marked = bool((verdict.heat > verdict.heat_limit).any())
            words = ("Marked: spots stranger than anything on a good bottle" if verdict.reject else
                     "Passed, but the marked spot came close to the limit" if marked else "No spot is strange enough to reject")
            st.image(overlay(photo, verdict.heat, verdict.heat_limit), caption=words, width="stretch")

with st.expander("How it decides, and what it cannot do"):
    m = inspector().meta
    st.markdown(
        f"- It is a **PatchCore** model. It never saw a defect in training. It learned what {m.get('fit_images')} good bottles look "
        "like, patch by patch, and measures how far each patch of a new photo is from anything it remembers.\n"
        f"- The limit comes from {m.get('held_back_images')} other good bottles: a bottle is rejected if it looks stranger than all of them.\n"
        "- It knows **one kind of bottle, one camera angle and one lighting setup**. A different bottle would need new photos of good "
        "ones and a new limit.\n"
        "- It says that something is odd and where. It does not name the defect.")
