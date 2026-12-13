"""Büyük veride ağırlıklı lojistik regresyon (float32, parça parça). sklearn'ün lbfgs'i ile aynı amaç işlevi.

sklearn, X'in float64 kopyasını çıkardığı için 525 bin × 3.072'de bellek yetmiyor. Buradaki çözücü veriyi kopyalamaz.
"""
import numpy as np
from scipy.optimize import minimize

CHUNK = 8192


def standardize_inplace(X):
    """X'i yerinde standartlaştırır; (ortalama, standart sapma) döndürür."""
    n = len(X)
    mean = sum(X[i:i + CHUNK].sum(0, dtype=np.float64) for i in range(0, n, CHUNK)) / n
    var = sum(((X[i:i + CHUNK] - mean) ** 2).sum(0) for i in range(0, n, CHUNK)) / n
    std = np.sqrt(var) + 1e-8
    for i in range(0, n, CHUNK):
        X[i:i + CHUNK] = (X[i:i + CHUNK] - mean) / std
    return mean, std


def fit_logistic(X, y, sample_weight, C, tol=1e-4, max_iter=500):
    """Ağırlıklı ortalama log-kayıp + ||w||² / (2·C·Σağırlık). (w, b, adım sayısı, çözücü mesajı) döndürür."""
    n, dim = X.shape
    total = sample_weight.sum()
    sign = np.where(y == 1, 1., -1.)
    weight, l2 = sample_weight / total, 1 / (C * total)

    def loss_and_grad(params):
        w, b = params[:dim].astype(np.float32), params[dim]
        loss, grad_w, grad_b = 0., np.zeros(dim), 0.
        for i in range(0, n, CHUNK):
            x, s, sw = X[i:i + CHUNK], sign[i:i + CHUNK], weight[i:i + CHUNK]
            margin = s * ((x @ w).astype(np.float64) + b)
            loss += (sw * np.logaddexp(0, -margin)).sum()
            residual = -s * sw / (1 + np.exp(np.clip(margin, -500, 500)))
            grad_w += (residual.astype(np.float32) @ x).astype(np.float64)
            grad_b += residual.sum()
        w64 = params[:dim]
        return loss + .5 * l2 * (w64 @ w64), np.r_[grad_w + l2 * w64, grad_b]

    options = dict(maxiter=max_iter, maxls=50, gtol=tol, ftol=64 * np.finfo(float).eps)
    res = minimize(loss_and_grad, np.zeros(dim + 1), jac=True, method="L-BFGS-B", options=options)
    return res.x[:dim], float(res.x[dim]), res.nit, res.message
