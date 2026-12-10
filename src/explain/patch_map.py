"""Yama katkı haritası (XAI, §8.28): donuk DINOv3 + doğrusal başlık skorunun yamalara tam ayrışımı.

Başlık, katman başına yama tokenlarının ortalamasını (L{k}_avg) kullandığı için s = w·x + b = ortalama_p(ℓ_p),
ℓ_p = w·h_p + b; h_p yama p'nin katman tokenlarının birleşimi. Yaklaşıklık yok (kayıtlı skorla fark yalnız fp16
yuvarlaması ve parti büyüklüğünden). Son katman last_hidden_state'tir (LN'li); Backbone.__call__ ile aynı tanım.
Harita "kararı etkileyen yerler"dir; token komşularının bilgisini de taşıdığı için "burası sahte" demek değildir.
"""
import numpy as np
import torch

from src.explain.patches import NP


class PatchScorer:
    """bb: src.features.backbones.Backbone; keys: "L18_avg" gibi anahtarlar (başlığın sırasıyla); w [D], b."""

    def __init__(self, bb, keys, w, b, batch=32):
        if any(not k.endswith("_avg") for k in keys):
            raise ValueError("yalnız avg havuzlama yamalara ayrışır")
        self.bb, self.batch, self.b = bb, batch, float(b)
        self.layers = [int(k[1:-4]) for k in keys]
        self.start = 1 + bb.n_reg
        w = np.asarray(w, np.float64)
        if w.shape != (len(keys) * bb.dim,):
            raise ValueError(f"w boyutu {w.shape}")
        self.w = w

    def _w(self, W):
        """[D, K] → katman başına [dim, K] (GPU, float64)."""
        t = torch.as_tensor(np.asarray(W, np.float64), device=self.bb.device)
        return t.reshape(len(self.layers), self.bb.dim, -1)

    @torch.inference_mode()
    def _run(self, x, W, token_mask=None):
        """x: uint8 [B, 3, 256, 256] → [B, katman, 256, K] float64 (GPU)."""
        bb = self.bb
        x = x.to(bb.device).float().div_(255)
        x = ((x - bb._mean) / bb._std).to(bb.spec.dtype)
        kw = {} if token_mask is None else {"bool_masked_pos": token_mask.to(bb.device)}
        o = bb.model(pixel_values=x, output_hidden_states=True, **kw)
        out = []
        for j, k in enumerate(self.layers):
            t = o.last_hidden_state if k == bb.n_layers else o.hidden_states[k]
            t = t[:, self.start:].double()
            if t.shape[1] != NP:
                raise ValueError(f"yama sayısı {t.shape[1]}")
            out.append(t @ W[j])
        return torch.stack(out, 1)

    def layers_ell(self, imgs, W=None, token_mask=None):
        """imgs: uint8 [N, 256, 256, 3] (numpy) → katman katkıları [N, katman, 256(, K)] (b eklenmemiş)."""
        one = W is None
        Wt = self._w(self.w[:, None] if one else W)
        out = []
        for i in range(0, len(imgs), self.batch):
            x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + self.batch])).permute(0, 3, 1, 2)
            tm = None if token_mask is None else torch.from_numpy(np.asarray(token_mask[i:i + self.batch], bool))
            out.append(self._run(x, Wt, tm).cpu().numpy())
        out = np.concatenate(out)
        return out[..., 0] if one else out

    def ell(self, imgs, token_mask=None):
        """Yama skorları ℓ [N, 256]; satır ortalaması = G3 skoru s."""
        return self.layers_ell(imgs, token_mask=token_mask).sum(1) + self.b

    def swap_scores(self, a, fill, masks):
        """Tek görüntü: masks [M, 256] yamalarında a yerine fill pikselleri → skorlar s [M]."""
        W = self._w(self.w[:, None])
        dev = self.bb.device
        ta, tf = (torch.from_numpy(np.ascontiguousarray(z)).to(dev).permute(2, 0, 1) for z in (a, fill))
        g = torch.from_numpy(np.asarray(masks, bool)).to(dev).reshape(-1, 1, 16, 16)
        px = g.repeat_interleave(16, 2).repeat_interleave(16, 3)
        out = []
        for i in range(0, len(px), self.batch):
            x = torch.where(px[i:i + self.batch], tf[None], ta[None])
            out.append(self._run(x, W)[..., 0].sum(1).mean(1).cpu().numpy())
        return np.concatenate(out) + self.b
