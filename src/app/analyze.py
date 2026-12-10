"""Görüntü → kanıt kartı (§8.32). Web arayüzünün tek giriş noktası: DINOv3-L/16, rc256, G3 ve G4 (dondurulmuş).

Hat eğitim ve değerlendirmedekiyle aynı: RGB'ye çevrilir, EXIF yönü ve ICC uygulanmaz, kısa kenar 256, merkez kırpma.
"""
import numpy as np
import torch
from PIL import Image

from src.config import ROOT
from src.explain.card import SINIF, Esik, esik_yukle, kart_yap, metin
from src.features.backbones import Backbone
from src.features.preprocess import Preprocess, to_tensor

KEYS = ["L18_avg", "L23_avg", "L24_avg"]


class Analiz:
    def __init__(self, device: str = "cuda", bb: Backbone | None = None):
        self.bb = bb or Backbone("dinov3_l16", device)
        self.prep = Preprocess("rc", 256)
        self.esik: Esik = esik_yukle()
        p = np.load(ROOT / "results" / "g2_g3" / "params_g3.npz")
        self.w, self.b = p["w"].astype(np.float64), float(p["b"])
        g4 = ROOT / "results" / "g4" / "full"
        q, sc = np.load(g4 / "lr_1.00e-02.npz"), np.load(g4 / "scaler.npz")
        self.W4, self.b4, self.mean4, self.scale4 = q["W"], q["b"], sc["mean"], sc["scale"]
        if self.W4.shape != (len(SINIF), len(self.w)):
            raise ValueError(f"G4 boyutu {self.W4.shape}")

    @torch.inference_mode()
    def skorla(self, img: Image.Image) -> tuple[float, np.ndarray]:
        """(G3 skoru s, G4 lojitleri [9])."""
        x = to_tensor(self.prep.geometry(img.convert("RGB")))[None]
        f = self.bb(x)
        v = np.concatenate([f[k][0].float().cpu().numpy() for k in KEYS]).astype(np.float64)
        return float(v @ self.w + self.b), ((v - self.mean4) / self.scale4) @ self.W4.T + self.b4

    def __call__(self, img: Image.Image, bicim: str | None = None) -> dict:
        """{"kart": …, "metin": Türkçe metin, "metin_en": İngilizce metin}"""
        s, L4 = self.skorla(img)
        k = kart_yap(s, L4, img.size, self.esik, bicim)
        return {"kart": k, "metin": metin(k), "metin_en": metin(k, "en")}
