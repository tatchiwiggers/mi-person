from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["views/home.py", "views/analysis.py", "views/project.py", "views/model.py"]


def app() -> AppTest:
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = app().run()
    at.switch_page(page).run()
    assert not at.exception


def test_home_shows_verdict_cards_and_tips():
    at = app().run()
    assert not at.exception
    assert "say something nice back" in at.success[0].value
    assert any("gratitude" in i.value for i in at.info)


def test_home_updates_for_new_text():
    at = app().run()
    at.text_area[0].set_value("This is the worst service I have ever had, I'm furious.")
    at.button[0].click().run()  # "Do the magic"
    assert not at.exception
    assert "chill a bit" in at.error[0].value


def test_analysis_runs_on_the_sample():
    at = app().run()
    at.switch_page("views/analysis.py").run()
    next(b for b in at.button if "sample" in b.label).click().run()
    assert not at.exception
    assert at.metric[0].value == "30"
    assert at.error, "the sample has negative reviews, so the triage list should not be empty"
