"""G4'ün (9 sınıflı model) ikinci sinyali: s4 = logsumexp(üretken model lojitleri) − gerçek lojiti."""
import numpy as np

from experiments.g3w.paths import G4_DIR

CHUNK = 4096


class G4Signal:
    def __init__(self):
        head, scaler = np.load(G4_DIR / "lr_1.00e-02.npz"), np.load(G4_DIR / "scaler.npz")
        self.W = (head["W"] / scaler["scale"]).astype(np.float64)
        self.b = head["b"] - self.W @ scaler["mean"]

    def __call__(self, X):
        out = []
        for i in range(0, len(X), CHUNK):
            logits = np.asarray(X[i:i + CHUNK], np.float64) @ self.W.T + self.b
            top = logits[:, 1:].max(1)
            out.append(top + np.log(np.exp(logits[:, 1:] - top[:, None]).sum(1)) - logits[:, 0])
        return np.concatenate(out)
