from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("page", ["views/analyze.py", "views/batch.py", "views/how_it_works.py"])
def test_page_runs(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    assert not at.exception


def test_analyze_page_updates_for_new_text():
    at = AppTest.from_file(str(ROOT / "views/analyze.py"), default_timeout=120).run()
    at.text_area[0].set_value("This is the worst service I have ever had, I'm furious.").run()
    assert not at.exception
    assert at.subheader[0].value == "Sentiment: negative"


def test_navigation_entry_point():
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
