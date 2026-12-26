"""Fast publication checks. The full CPU retrain and refit are opt-in."""
import json
import shutil

import pytest

from studies.lantern import field_controls, verify
from studies.shortcut import score


def test_archived_results(capsys):
    verify.manifest()
    verify.check_rebuild()
    verify.check_text()
    verify.check_codes()
    capsys.readouterr()
    field_controls.check(verify.DATA / "fieldstudy-grid.json")
    expected = (verify.HERE / "evidence" / "field-controls.txt").read_text()
    assert capsys.readouterr().out == expected


def test_changed_weights_are_rejected(tmp_path):
    root = tmp_path / "study"
    shutil.copytree(verify.HERE, root)
    checkpoint = root / "artifacts" / "apprentice.empress"
    content = bytearray(checkpoint.read_bytes())
    content[-1] ^= 1
    checkpoint.write_bytes(content)
    with pytest.raises(ValueError, match="Changed file artifacts/apprentice"):
        verify.manifest(root)


@pytest.mark.parametrize("fault,reason", [
    ("missing", "Incomplete grid"),
    ("duplicate", "Duplicate or unknown"),
    ("gold", "Gold disagrees"),
])
def test_broken_grid_is_rejected(tmp_path, fault, reason):
    grid = verify.load("fieldstudy-grid")
    rows = grid["rows"]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    else:
        rows[0][3] = "wrong answer"
    path = tmp_path / "grid.json"
    path.write_text(json.dumps(grid))
    with pytest.raises(ValueError, match=reason):
        field_controls.check(path)


def test_reversed_training_overlap_is_rejected(monkeypatch):
    original = verify.load
    lessons = original("lessons")
    evidence, claim, gold = lessons["heldout"][0]
    lessons["train"].append([evidence[::-1], claim, gold])
    monkeypatch.setattr(verify, "load", lambda n: lessons if n == "lessons" else original(n))
    with pytest.raises(ValueError, match="Training overlap"):
        verify.check_text()


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"id":"a"}\n' * 2)
    with pytest.raises(ValueError, match="duplicate id"):
        score.load(path)


def test_substituted_ids_are_rejected():
    with pytest.raises(ValueError, match="wrong id set"):
        score.score({"different": "UNRESOLVED"}, {"original": {}})
