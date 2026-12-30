import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_tz import data, scoring
from ml_tz.rules import find_rules, yes_no_table

ROOT = Path(__file__).resolve().parent.parent
LESSONS = sorted(ROOT.glob("[1-6]_*/**/lesson.ipynb"))


def test_there_are_three_examples_of_every_type():
    types = {}
    for lesson in LESSONS:
        types.setdefault(lesson.parent.parent, []).append(lesson.parent.name)
    assert len(LESSONS) == 33 and len(types) == 11
    assert all(len(names) == 3 for names in types.values())


@pytest.mark.parametrize("lesson", LESSONS, ids=lambda p: p.parent.name)
def test_lesson_is_complete_and_was_run(lesson):
    notebook = json.loads(lesson.read_text(encoding="utf-8"))
    text = "".join("".join(cell["source"]) for cell in notebook["cells"])
    link = f"blob/main/{lesson.relative_to(ROOT).as_posix()}"
    assert link in text, "the Colab button points to the wrong place"
    assert "TAKEAWAY" not in text
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert any(cell["outputs"] for cell in code)
    assert not any(out["output_type"] == "error" for cell in code for out in cell["outputs"])


def test_readme_links_exist():
    for readme in [ROOT / "README.md", *ROOT.glob("[1-6]_*/README.md")]:
        for target in re.findall(r"\]\((?!https?:|#)([^)]+)\)", readme.read_text(encoding="utf-8")):
            assert (readme.parent / target).exists(), f"{readme.name}: {target}"


def test_changed_download_is_refused(tmp_path, monkeypatch):
    source = tmp_path / "bad.csv"
    source.write_text("tampered")
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setitem(data.SOURCES, "gold.csv", (source.as_uri(), "0" * 64))
    with pytest.raises(RuntimeError, match="checksum"):
        data.fetch("gold.csv")
    assert not (tmp_path / "data" / "gold.csv").exists()


def test_rules_have_the_right_numbers():
    baskets = pd.Series([{"bread", "milk"}, {"bread", "milk"}, {"bread"}, {"eggs"}])
    rules = find_rules(yes_no_table(baskets), min_support=0.25, min_confidence=0.1)
    rule = rules[(rules["if"] == "bread") & (rules["then"] == "milk")].iloc[0]
    assert rule["support"] == pytest.approx(0.5)
    assert rule["confidence"] == pytest.approx(2 / 3)
    assert rule["lift"] == pytest.approx(4 / 3)


def test_verdict_respects_direction(capsys):
    scoring.RESULTS.clear()
    scoring.report("mistake", 5, 10, "simple", better="lower")
    scoring.report("mistake", 10, 5, "simple", better="lower")
    scoring.report("score", 1.01, 1.0, "simple")
    assert [r["verdict"] for r in scoring.RESULTS] == ["model wins", "simple way wins", "about the same"]
    scoring.RESULTS.clear()


def test_simulated_money_is_repeatable():
    first, second = data.mobile_money(500), data.mobile_money(500)
    pd.testing.assert_frame_equal(first, second)
    assert np.isfinite(first.drop(columns=["new_contact", "fraud"])).all().all()
