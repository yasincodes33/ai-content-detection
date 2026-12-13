"""Donuk backbone'lar: yükleme, normalizasyon ve katman × havuzlama özellikleri.

Kurallar (Makale Notları/kod_oturumu_kararlari.md, 1.3 ve 1.8):
- Son katman final LN'den SONRA alınır. DINOv2/v3'te last_hidden_state zaten LN'li; CLIP'te LN'siz olduğu için
  post_layernorm elle uygulanır.
- Ara katmanlar ham alınır (LN yok); LR ve kNN öncesi StandardScaler zorunlu.
- cls = CLS token'ı; avg = patch token'larının ortalaması (CLS ve register'lar hariç); proj = CLIP'in ortak gömme
  uzayındaki görüntü gömmesi (yalnızca CLIP; K3-v2 yakın kopya araması CLIP-B/32'nin proj'unu kullanır).
- DINOv3 fp16'da taşıyor (register'larda ham aktivasyon ~157k > 65.504) → bf16. Çıktılar fp16 döner
  (CLS/AVG'de en büyük değer ~1.200).
"""
import os
from dataclasses import dataclass

import torch

from src.config import model_cache
from src.model_assets import DINO_REPO, DINO_REVISION

_hf = model_cache()
if _hf:
    os.environ.setdefault("HF_HUB_CACHE", str(_hf))  # transformers içe aktarılmadan önce ayarlanmalı

from transformers import AutoModel, CLIPVisionModelWithProjection  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP_NORM = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


@dataclass(frozen=True)
class BackboneSpec:
    repo: str
    kind: str              # "dino" | "clip"
    res: int               # varsayılan girdi çözünürlüğü
    dtype: torch.dtype
    norm: tuple            # (ortalama, std)
    layers: tuple          # 1 tabanlı; son eleman son katmandır (LN'li)


BACKBONES = {
    "dinov3_l16": BackboneSpec(DINO_REPO, "dino", 256, torch.bfloat16,
                               IMAGENET, (12, 18, 23, 24)),
    "dinov2_l14_reg": BackboneSpec("facebook/dinov2-with-registers-large", "dino", 224, torch.float16,
                                   IMAGENET, (12, 18, 23, 24)),
    "clip_l14": BackboneSpec("openai/clip-vit-large-patch14", "clip", 224, torch.float16, CLIP_NORM, (12, 18, 23, 24)),
    "clip_b32": BackboneSpec("openai/clip-vit-base-patch32", "clip", 224, torch.float16, CLIP_NORM, (12,)),
}


class Backbone:
    def __init__(self, name: str, device: str = "cuda"):
        self.name, self.spec, self.device = name, BACKBONES[name], device
        b = self.spec
        model_cls = CLIPVisionModelWithProjection if b.kind == "clip" else AutoModel
        level = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()            # CLIP'in metin kodlayıcısı ağırlıkları için "UNEXPECTED" raporu
        try:
            options = {"revision": DINO_REVISION} if b.repo == DINO_REPO else {}
            self.model = model_cls.from_pretrained(
                b.repo, dtype=b.dtype, cache_dir=str(_hf), local_files_only=True, **options
            ).to(device).eval()
        finally:
            hf_logging.set_verbosity(level)
        cfg = self.model.config
        vcfg = getattr(cfg, "vision_config", cfg)
        self.n_layers = vcfg.num_hidden_layers
        self.n_reg = getattr(vcfg, "num_register_tokens", 0) or 0
        self.dim = vcfg.hidden_size
        self.revision = getattr(cfg, "_commit_hash", None)
        if b.repo == DINO_REPO and self.revision != DINO_REVISION:
            raise ValueError(f"DINOv3 sürümü uyuşmuyor. Beklenen: {DINO_REVISION}, bulunan: {self.revision}")
        if b.layers[-1] != self.n_layers:
            raise ValueError(f"{name}: son katman {self.n_layers}, kayıtta {b.layers[-1]}")
        mean, std = b.norm
        self._mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self._post_ln = self.model.vision_model.post_layernorm if b.kind == "clip" else None

    def dims(self) -> dict[str, int]:
        d = {f"L{k}_{h}": self.dim for k in self.spec.layers for h in ("cls", "avg")}
        if self.spec.kind == "clip":
            d["proj"] = self.model.config.projection_dim
        return d

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: uint8 [B, 3, H, W] → {anahtar: fp16 [B, D]} (GPU'da)."""
        x = x.to(self.device, non_blocking=True).float().div_(255)
        x = ((x - self._mean) / self._std).to(self.spec.dtype)
        o = self.model(pixel_values=x, output_hidden_states=True)
        start, out = 1 + self.n_reg, {}
        for k in self.spec.layers:
            t = o.hidden_states[k]                      # hidden_states[0] gömme katmanı; k = k. bloğun çıktısı
            if k == self.n_layers:
                t = self._post_ln(t) if self._post_ln is not None else o.last_hidden_state
            out[f"L{k}_cls"] = t[:, 0]
            out[f"L{k}_avg"] = t[:, start:].float().mean(1)
        if self.spec.kind == "clip":
            out["proj"] = o.image_embeds
        return {k: v.to(torch.float16) for k, v in out.items()}

    def safe_call(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Bellek yetmezse batch'i ikiye bölerek dener."""
        try:
            return self(x)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(x) == 1:
                raise
            a, b = self.safe_call(x[: len(x) // 2]), self.safe_call(x[len(x) // 2:])
            return {k: torch.cat([a[k], b[k]]) for k in a}
