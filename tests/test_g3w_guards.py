"""Dondurulmuş dosyalara dokunmadan G3-W korumalarını sınar."""
import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("torch")          # GitHub'daki hafif ortamda torch yok

from experiments.g3w import common, final_exam  # noqa: E402
from experiments.g3w.own_photos import photo_paths  # noqa: E402


def test_reports_never_replace_previous_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RESULTS", tmp_path)
    report = final_exam.Report(None)
    for i, suffix in enumerate(("", "_extra", "_003", "_004")):
        report.rows = [{"run": i}]
        assert report.save() == tmp_path / f"exam_results{suffix}.csv"
    assert (tmp_path / "exam_results_extra.csv").read_text().splitlines() == ["run", "1"]
    first = common.new_run_dir(tmp_path / "trial")
    assert common.new_run_dir(first) == first / "run_001"
    assert common.new_run_dir(first) == first / "run_002"


def test_frozen_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RESULTS", tmp_path)
    params = tmp_path / "test.npz"
    params.write_bytes(b"v1")
    zones = {"sha256": hashlib.sha256(b"v1").hexdigest()}
    (tmp_path / "zones.json").write_text(json.dumps(zones))
    assert final_exam.frozen(params.name, "zones.json") == zones
    params.write_bytes(b"v2")
    with pytest.raises(ValueError):
        final_exam.frozen(params.name, "zones.json")


def test_photo_identity(tmp_path):
    keys = ["first", "second"]
    index = tmp_path / "index.json"
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    with pytest.raises(FileNotFoundError):
        photo_paths(tmp_path, index, keys)
    photo_paths(tmp_path, index, keys, register=True)
    assert "a.jpg" not in index.read_text()
    with pytest.raises(FileExistsError):
        photo_paths(tmp_path, index, keys, register=True)
    new = a.rename(tmp_path / "z.jpg")
    assert photo_paths(tmp_path, index, keys) == [new, b]
    with pytest.raises(ValueError):
        photo_paths(tmp_path, index, keys[::-1])
    for content in (b"changed", b"two"):
        new.write_bytes(content)
        with pytest.raises(ValueError):
            photo_paths(tmp_path, index, keys)


def test_small_batch_updates_and_preserves_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from src.models.mlp import build_mlp, fit_mlp, save_ensemble, load_ensemble

    X = np.arange(12, dtype=np.float32).reshape(4, 3)
    y, weights = np.zeros(4), np.ones(4)
    torch.manual_seed(0)
    before = build_mlp(3, 8)
    net = fit_mlp(X, y, weights, hidden=8, epochs=1, device="cpu")
    assert any(not torch.equal(a, b) for a, b in zip(before.parameters(), net.parameters()))
    path = tmp_path / "head.npz"
    save_ensemble(path, [net], np.zeros(3), np.ones(3))
    with pytest.raises(FileExistsError):
        save_ensemble(path, [before], np.zeros(3), np.ones(3))
    np.testing.assert_allclose(load_ensemble(path)(X), net(torch.from_numpy(X)).detach().numpy()[:, 0])
    with pytest.raises(ValueError):
        fit_mlp(X[:0], y[:0], weights[:0], device="cpu")


def test_frozen_files_block_training_and_calibration(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from experiments.g3w import freeze_g3w2, train_final_mlp

    monkeypatch.setattr(common, "RESULTS", tmp_path)
    monkeypatch.setattr(train_final_mlp, "OUTPUT", tmp_path / "params_g3w2.npz")
    zones = tmp_path / "zones_g3w2.json"
    zones.write_bytes(b"thresholds")
    train_final_mlp.OUTPUT.write_bytes(b"weights")
    with pytest.raises(FileExistsError):
        train_final_mlp.main("B2t")
    with pytest.raises(FileExistsError):
        freeze_g3w2.main()
    assert zones.read_bytes() == b"thresholds"
    assert train_final_mlp.OUTPUT.read_bytes() == b"weights"
