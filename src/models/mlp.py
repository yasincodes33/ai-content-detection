"""Küçük sinir ağı başlık: 3.072 özellik → gizli katman (GELU, dropout) → tek skor."""
import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

CHUNK = 4096


def build_mlp(dim, hidden, dropout=.3):
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))


def fit_mlp(X, y, sample_weight, hidden=256, epochs=4, lr=1e-3, weight_decay=.1, batch=1024, seed=0, device="cuda"):
    """X standartlaştırılmış float32 olmalı. Ağırlıklar ortalaması 1 olacak biçimde verilir."""
    if len(X) == 0 or batch <= 0 or epochs <= 0:
        raise ValueError("Eğitim kümesi boş olamaz. Batch ve tur sayısı pozitif olmalı.")
    if len(y) != len(X) or len(sample_weight) != len(X):
        raise ValueError("Özellik, etiket ve ağırlık sayıları eşleşmiyor.")
    # §8.38: Tam gruplar varsa eski sıra ve öğrenme oranı takvimi korunur.
    # Daha küçük kümelerde tüm örnekler tek adımda kullanılır.
    batch = min(batch, len(X))
    torch.manual_seed(seed)
    net = build_mlp(X.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=weight_decay)
    steps = len(X) // batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * epochs)
    target = torch.tensor(y, dtype=torch.float32, device=device)
    weight = torch.tensor(sample_weight, dtype=torch.float32, device=device)
    for _ in range(epochs):
        order = torch.randperm(len(X)).numpy()
        for i in range(0, steps * batch, batch):
            rows = np.sort(order[i:i + batch])
            x, idx = torch.from_numpy(X[rows]).to(device), torch.from_numpy(rows).to(device)
            loss = binary_cross_entropy_with_logits(net(x)[:, 0], target[idx], reduction="none")
            loss = (loss * weight[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    return net.eval()


@torch.no_grad()
def mlp_scores(net, X, mean, std):
    """Ham özelliklerden skor; standartlaştırma burada yapılır."""
    device = next(net.parameters()).device
    mean, std = (torch.as_tensor(np.asarray(v, np.float32), device=device) for v in (mean, std))
    out = []
    for i in range(0, len(X), CHUNK):
        x = torch.from_numpy(np.array(X[i:i + CHUNK])).to(device).float()
        out.append(net((x - mean) / std)[:, 0].cpu().numpy())
    return np.concatenate(out)


def save_ensemble(path, nets, mean, std, **info):
    """Aynı yapıdaki ağları tek npz'ye yazar; load_ensemble ile okunur."""
    state = {f"net{i}_{k}": v.cpu().numpy() for i, net in enumerate(nets) for k, v in net.state_dict().items()}
    with open(path, "xb") as stream:
        np.savez(stream, n_nets=len(nets), mean=np.float32(mean), std=np.float32(std), **state, **info)


def load_ensemble(path, device="cpu"):
    """Ham özellik dizisi → ağların ortalama skoru (fonksiyon)."""
    z, nets = np.load(path), []
    for i in range(int(z["n_nets"])):
        state = {k.removeprefix(f"net{i}_"): torch.from_numpy(z[k]) for k in z.files if k.startswith(f"net{i}_")}
        hidden, dim = state["0.weight"].shape
        net = build_mlp(dim, hidden)
        net.load_state_dict(state)
        nets.append(net.eval().to(device))
    return lambda X: np.mean([mlp_scores(net, X, z["mean"], z["std"]) for net in nets], 0)
