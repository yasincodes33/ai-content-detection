"""Ağ, özel fotoğraf ve gerçek skor olmadan S2 sözleşmesi."""
import hashlib
import json
import sys

import pytest
from PIL import Image

from experiments.g3w import s2_exam as s2


def test_fixed_bytes_and_path(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"original")
    expected = hashlib.sha256(b"original").hexdigest()
    assert s2.verified(tmp_path, "data", expected) == b"original"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA"):
        s2.verified(tmp_path, "data", expected)
    with pytest.raises(ValueError, match="dışında"):
        s2.verified(tmp_path, "../data", expected)


@pytest.mark.parametrize("size,group,height", [
    ((1664, 936), "YZ", 824), ((2560, 1440), "YZ", 1267),
    ((1440, 2560), "YZ", 2560), ((1600, 900), "whatsapp", 900),
    ((4032, 3024), "orijinal", 3024), ((1600, 900), "es", 900),
])
def test_crop_only_horizontal_ai(size, group, height):
    img = Image.new("L", size)
    img.putpixel((0, 0), 42)
    view = s2.primary_view(img, group)
    assert view.size == (size[0], height)
    assert view.getpixel((0, 0)) == 42 and img.size == size


def test_rules_and_targets_are_distinct():
    result = s2.criteria(58, 56, 0, 20, 6)
    assert not result["rule_2"] and result["rule_4"]
    assert result["combined_unsure_delta_pp"] == 10
    assert all(result["targets_only"].values())
    result = s2.criteria(54, 54, 2, 23, 7)
    assert result["rule_2"] and not result["rule_4"]
    assert not any(result["targets_only"].values())


def fake_rows():
    rows = []
    for i in range(118):
        ai = i >= 40
        label = "ai" if ai else "real"
        row = dict(id=str(i), grup="YZ" if ai else "whatsapp" if i >= 30 else "orijinal",
                   konu=str((i-40) % 60) if ai else "", kaynak="demo", yon="test",
                   crop_px=12 if i >= 100 else 0, site_pixel=label, site_final=label, kind="none", method=None, signed=False)
        for m in s2.MODELS:
            row.update({m: label, "raw_" + m: label, m + "_score": float(ai)})
        rows.append(row)
    return rows + [dict(r, grup="es", g3w2="ai", g3w2_score=2.) for r in rows[30:40]]


def test_pairs_excluded_and_paired_by_id():
    rows = fake_rows()
    pairs = s2.comparisons(rows[::-1])
    assert len(pairs) == 10 and pairs[0]["g3w2_delta"] == -2.
    with pytest.raises(ValueError):
        s2.comparisons(rows[:-1] + rows[-2:-1])


def test_report_and_topic_weighting(tmp_path):
    pytest.importorskip("torch")
    rows = fake_rows()
    rows[40]["g3w2"] = "unsure"
    rows[40]["site_pixel"] = "unsure"
    report = s2.summarize(rows)
    item = report["g3w2"]
    assert item["counts"]["real"]["real"] == 40
    assert item["counts"]["ai"]["ai"] == 77
    assert item["coverage_pct"] == pytest.approx(11700/118)
    assert item["answered_accuracy_pct"] == 100 and item["auc"] == 1
    assert item["equal_topic_hit_pct"] == pytest.approx(5950/60)
    assert report["site"]["changed_ai"] == 1
    assert report["paired_hits"]["only_g3"] == ["40"]
    assert not report["acceptance"]["rule_2"]
    path = tmp_path / "summary.json"
    s2.save_json(path, report)
    assert json.loads(path.read_text(encoding="utf8"))["g3"]["hit_pct"] == 100
    with pytest.raises(FileExistsError):
        s2.save_json(path, {})
    with pytest.raises(ValueError):
        s2.summarize(rows[1:])


def test_exam_requires_explicit_confirmation(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["s2_exam.py", "exam"])
    with pytest.raises(SystemExit) as exc:
        s2.main()
    assert exc.value.code == 2


def test_default_never_builds_engine(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["s2_exam.py"])
    monkeypatch.setattr(s2, "assets", lambda: {})
    monkeypatch.setattr(s2, "inventory", lambda *_: [])
    monkeypatch.setattr("importlib.metadata.version", lambda _: "demo")
    monkeypatch.setattr(s2, "Engine", lambda: pytest.fail("Model yüklenmemeli"))
    s2.main()


def test_simulated_run_writes_once(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from experiments.g3w import paths

    class FakeEngine:
        device = "test"

        def evaluate(self, row, data):
            return row

    monkeypatch.setattr(paths, "DATA", tmp_path)
    monkeypatch.setattr(s2, "Engine", FakeEngine)
    monkeypatch.setattr(s2, "assets", lambda: {})
    monkeypatch.setattr(s2, "inventory", lambda *_: [dict(r, dosya="mock", sha256="mock") for r in fake_rows()])
    monkeypatch.setattr(s2, "verified", lambda *_: b"mock")
    monkeypatch.setattr("importlib.metadata.version", lambda _: "demo")
    monkeypatch.setattr(sys, "argv", ["s2_exam.py", "exam", "--confirm", s2.LISTS["S2.csv"][:12]])
    s2.main()
    folder = tmp_path / "S2_sonuclari"
    for name, lines in [("predictions.csv", 119), ("pairs.csv", 11), ("progress.jsonl", 128)]:
        assert len((folder / name).read_text(encoding="utf8").splitlines()) == lines
    with pytest.raises(FileExistsError):
        s2.main()
