"""Görüntü → kanıt kartı (§8.32, §8.43). Sitenin modele tek giriş noktası: DINOv3-L/16, rc256 ve G3-W3 (dondurulmuş,
5 ağlık MLP topluluğu).

Hat eğitim ve değerlendirmedekiyle aynı: RGB'ye çevrilir, ICC uygulanmaz, kısa kenar 256, merkez kırpma. EXIF yönü
siteye gelen fotoğrafta realis/photo.py'de uygulanır (G3-W3 düz okunmuş telefon fotoğraflarıyla da eğitildi).
"""
import hashlib
import json

import numpy as np
import torch
from PIL import Image

from src.explain.card import ZONES_FILE, explain, load_thresholds, make_card
from src.features.backbones import Backbone
from src.features.preprocess import Preprocess, to_tensor
from src.models.mlp import load_ensemble

KEYS = ["L18_avg", "L23_avg", "L24_avg"]
PARAMS_FILE = ZONES_FILE.parent / "params_g3w3.npz"


def load_head(device: str):
    """Dondurulmuş G3-W3: dosyanın SHA256'sı bölge dosyasındakiyle aynı olmalı."""
    expected = json.loads(ZONES_FILE.read_text(encoding="utf-8"))["sha256"]
    if hashlib.sha256(PARAMS_FILE.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{PARAMS_FILE.name} değişmiş: SHA256 bölge dosyasındakiyle aynı değil")
    return load_ensemble(PARAMS_FILE, device)


class Analyzer:
    def __init__(self, device: str = "cuda", backbone: Backbone | None = None):
        self.backbone = backbone or Backbone("dinov3_l16", device)
        self.prep = Preprocess("rc", 256)
        self.thresholds = load_thresholds()
        self.head = load_head(device)

    @torch.inference_mode()
    def score(self, img: Image.Image) -> float:
        """G3-W3 skoru s."""
        x = to_tensor(self.prep.geometry(img.convert("RGB")))[None]
        out = self.backbone(x)
        v = np.concatenate([out[k][0].float().cpu().numpy() for k in KEYS])
        return float(self.head(v[None].astype(np.float32))[0])

    def __call__(self, img: Image.Image, file_format: str | None = None) -> dict:
        """{"card": kanıt kartı, "text": Türkçe metin, "text_en": İngilizce metin}"""
        card = make_card(self.score(img), img.size, self.thresholds, file_format)
        return {"card": card, "text": explain(card), "text_en": explain(card, "en")}
