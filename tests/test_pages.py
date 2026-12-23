"""Open every page the way a visitor would and press the main controls."""
import datetime as dt
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from views import shift  # noqa: E402


def open_page(name: str) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    if name != "inspect":
        app.switch_page(f"views/{name}_page.py").run()
    assert not app.exception, app.exception
    return app


def words(app: AppTest) -> str:
    return " ".join(str(getattr(e, "value", "")) + str(getattr(e, "body", "")) for e in app.main)


@pytest.mark.parametrize("name", ["inspect", "line", "diagnose", "results"])
def test_page_opens_with_the_credit_line(name):
    app = open_page(name)
    assert "Made by Shreeji Kumawat out of interest in Orora" in words(app)


def test_line_page_runs_every_kind_of_shift():
    app = open_page("line")
    for choice in shift.CHOICES:
        app.selectbox(key="choice").select(choice).run()
        assert not app.exception, (choice, app.exception)
        assert app.session_state["shift_label"] == choice


def test_time_and_level_carry_over_between_pages():
    app = open_page("line")
    app.slider(key="clock").set_value(dt.time(12, 0)).run()
    assert app.session_state["now"] == 360
    app.switch_page("views/diagnose_page.py").run()
    assert app.slider(key="look").value == dt.time(12, 0)
    app.slider(key="look").set_value(dt.time(13, 0)).run()
    app.switch_page("views/line_page.py").run()
    assert app.slider(key="clock").value == dt.time(13, 0)


def test_playing_moves_time_and_stops_at_the_end():
    app = open_page("line")
    before = app.session_state["now"]
    next(b for b in app.button if "Play" in b.label).click().run()
    assert app.session_state["playing"] and app.session_state["now"] > before
    app.session_state["now"] = 475
    app.run()
    assert app.session_state["now"] == 480 and not app.session_state["playing"]


def test_reveal_names_the_real_fault():
    app = open_page("diagnose")
    next(b for b in app.button if "Reveal" in b.label).click().run()
    assert not app.exception
    assert "The diagnosis was right." in words(app)


@pytest.mark.parametrize("name, key", [("line", "clock"), ("diagnose", "look")])
def test_slider_is_left_alone_while_a_visitor_moves_it(name, key):
    app = open_page(name)
    app.slider(key=key).set_value(dt.time(12, 0)).run()
    assert app.session_state["now"] == 360
    # Sending a time back here would pull a slider that is still moving to an older time.
    assert not app.slider(key=key).proto.set_value
