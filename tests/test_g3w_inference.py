"""G3-W modellerinin eğitim çıktısının ve Realis kararlarının tutarlılığı."""
import io
import json
import math
import os

import numpy as np
import pytest
from PIL import Image

from src.explain.card import load_thresholds, make_card, with_provenance


def test_exact_boundaries_and_probability():
    t = load_thresholds()
    for score, expected in [(t.a, "real"), (math.nextafter(t.a, math.inf), "unsure"),
                            (math.nextafter(t.b, -math.inf), "unsure"), (t.b, "ai")]:
        card = make_card(score, (640, 480), t)
        assert card["decision"] == expected
        assert card["p_ai"] == round(1 / (1 + math.exp(-(score * t.slope + t.intercept))), 6)


@pytest.mark.parametrize("kind, signed, expected", [
    ("ai", True, "ai"), ("ai", False, "ai"), ("ai_edited", True, "ai"),
    ("invalid", False, "real"), ("camera", True, "real"), ("none", False, "real"),
])
def test_file_label_preserves_pixel_result(kind, signed, expected):
    # Mevcut karar kuralını belgeler. İmzasız etiketin güvenilir olduğu anlamına gelmez.
    model = make_card(-5, (300, 300), load_thresholds())
    before = json.loads(json.dumps(model))
    result = with_provenance(model, {"kind": kind, "signed": signed})
    assert result["decision"] == expected
    assert result["model_decision"] == "real"
    assert result["score"] == before["score"] and result["p_ai"] == before["p_ai"]
    assert model == before


def test_five_networks_average_standardized_logits(tmp_path):
    torch = pytest.importorskip("torch")
    from src.models.logistic import standardize_inplace
    from src.models.mlp import build_mlp, load_ensemble, save_ensemble

    raw = np.random.default_rng(42).normal(5, 3, (37, 12)).astype(np.float32)
    train = raw.copy()
    mean, std = standardize_inplace(train)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        nets = [build_mlp(12, 8).eval() for _ in range(5)]
    with torch.no_grad():
        expected = torch.stack([net(torch.from_numpy(train))[:, 0] for net in nets]).mean(0).numpy()
    path = tmp_path / "five.npz"
    save_ensemble(path, nets, mean, std)
    predict = load_ensemble(path, "cpu")
    np.testing.assert_allclose(predict(raw), expected, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(predict(raw[:1]), expected[:1], atol=1e-6, rtol=1e-5)


def test_missing_and_modified_head(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.app import analyze

    path = tmp_path / "weights.npz"
    monkeypatch.setattr(analyze, "PARAMS_FILE", path)
    with pytest.raises(FileNotFoundError):
        analyze.load_head("cpu")
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA256"):
        analyze.load_head("cpu")


@pytest.mark.parametrize("width,height,orientation", [(515, 299, 1), (199, 377, 1), (256, 256, 1), (563, 303, 6)])
def test_extraction_and_site_inputs(width, height, orientation, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip('pillow_heif')
    from experiments.g3w.extract_features import KEYS, render
    from realis.photo import read_photo
    from src.app import analyze

    rgb = np.random.default_rng(421).integers(0, 256, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[274] = orientation
    Image.fromarray(rgb).save(buf, format="JPEG", quality=94, exif=exif)
    data = buf.getvalue()
    _, train, error = render((0, data, "test", 0, 0, ["upright"], 256))
    assert error is None
    assert tuple(KEYS) == tuple(analyze.KEYS) == ("L18_avg", "L23_avg", "L24_avg")

    def backbone(x):
        np.testing.assert_array_equal(x.permute(0, 2, 3, 1).numpy(), train)
        return {key: torch.full((1, 1024), float(i)) for i, key in enumerate(KEYS)}

    def head(x):
        np.testing.assert_array_equal(x, np.repeat([[0, 1, 2]], 1024, axis=1))
        return np.array([0.0])

    monkeypatch.setattr(analyze, "load_head", lambda device: head)
    analyzer = analyze.Analyzer("cpu", backbone=backbone)
    assert analyzer.score(read_photo(data).img) == 0.0


@pytest.mark.skipif(os.environ.get("REALIS_INTEGRATION") != "1", reason="Gerçek ağırlıklar için REALIS_INTEGRATION=1")
def test_offline_realis_api(monkeypatch):
    """Gerçek omurga ve başlık. Flask test istemcisi dışarıya port açmaz."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from realis.api import API_ROOT, create_app, load_samples
    from src.app.analyze import Analyzer, PARAMS_FILE
    from src.model_assets import DINO_REVISION

    references = {"balloon": ("ai", 20.0857), "lakeside": ("real", -10.5161), "coral": ("unsure", 0.5383)}
    samples = load_samples()
    assert {row["id"] for row in samples} == set(references), "Üç GenImage örneği gerekli."
    with np.load(PARAMS_FILE) as params:
        assert int(params["n_nets"]) == 5 and params["mean"].shape == (3072,)
    model = Analyzer("cpu")
    assert model.backbone.revision == DINO_REVISION
    client = create_app(lambda: model, samples).test_client()
    for key, (decision, score) in references.items():
        response = client.post(f"{API_ROOT}/samples/{key}/analyses",
                               headers={"X-Realis": "1", "Content-Type": "application/octet-stream"})
        assert response.status_code == 200
        card = response.get_json()["card"]
        assert card["model"] == "g3w3"
        assert card["decision"] == card["model_decision"] == decision
        assert card["score"] == pytest.approx(score, abs=0.01)
