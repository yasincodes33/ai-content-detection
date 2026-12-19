"""W3-J sınavının hesapları: küçük yapay tablolarla, model ve görüntü olmadan."""
import sys

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT

sys.path.insert(0, str(ROOT / "experiments/g3w3"))
pytest.importorskip("torch")
if not (ROOT / "results/g3w3/w3i/w3i_frozen.json").exists():
    pytest.skip("W3-I eşikleri yok", allow_module_level=True)
exam = pytest.importorskip("w3j_exam")

LIMITS = {m: dict(comparison_threshold=0., lower=-1., upper=1.) for m in ("g3w2", "g3w3")}


def table(old, new, group="a", cluster=None):
    return pd.DataFrame(dict(exam_set="Q", group=group, y=1, cluster=range(len(old)) if cluster is None else cluster,
                             g3w2=np.array(old, float), g3w3=np.array(new, float)))


def test_groups_have_equal_weight():
    data = pd.concat([table([-1] * 90, [1] * 90, "big"), table([1] * 10, [1] * 10, "small")], ignore_index=True)
    change = exam.paired_change(data, LIMITS, ["big", "small"])
    assert change["g3w2"] == 50 and change["g3w3"] == 100 and change["change"] == 50


def test_interval_resamples_whole_clusters():
    old, new = [-1] * 100, [1] * 50 + [-1] * 50
    single = exam.paired_change(table(old, new), LIMITS, ["a"])
    clustered = exam.paired_change(table(old, new, cluster=[0] * 50 + [1] * 50), LIMITS, ["a"])
    assert single["ci_high"] - single["ci_low"] < 25
    assert clustered["ci_low"] == 0 and clustered["ci_high"] == 100


def test_site_zones_include_their_limits():
    rates = exam.decision_rates(table([-1, 0, 1, 2], [-2, -1, -.5, 1]), LIMITS, exam.MODEL_FILES).set_index("detector")
    assert tuple(rates.loc["g3w2", ["site_real", "site_unsure", "site_ai", "ai_rate"]]) == (25, 25, 50, 75)
    assert tuple(rates.loc["g3w3", ["site_real", "site_unsure", "site_ai", "ai_rate"]]) == (50, 25, 25, 25)


def test_exam_needs_the_model_hash(monkeypatch):
    frozen = {"g3w3": dict(sha256="a" * 64)}
    monkeypatch.setattr(exam, "load_models", lambda names: (frozen, {}))
    with pytest.raises(SystemExit, match="confirm"):
        exam.exam("yanlis")


def test_exam_needs_committed_files(monkeypatch):
    monkeypatch.setattr(exam, "load_models", lambda names: ({"g3w3": dict(sha256="a" * 64)}, {}))
    monkeypatch.setattr(exam, "git", lambda *command: "?? dosya" if command[0] == "status" else "x")
    with pytest.raises(SystemExit, match="push"):
        exam.exam("a" * 12)
