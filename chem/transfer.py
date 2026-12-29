"""Calibration transfer using at most 6 paired standard samples."""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from .model import predict


def pick_standards(x, k):
    """Kennard-Stone selection on source spectra (no labels, no target scanner data)."""
    if k > 6:
        raise ValueError(f"Task allows at most 6 paired standards; requested {k}")
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    sel = list(np.unravel_index(d.argmax(), d.shape))
    while len(sel) < k:
        rest = [i for i in range(len(x)) if i not in sel]
        sel.append(max(rest, key=lambda i: d[i, sel].min()))
    return np.array(sel[:k], dtype=int)


def fit_transfer(method, model, xm, xs, window=3, ncomp=2):
    """Fit a transfer correction using paired standard spectra (master, target)."""
    if method == "none":
        return {"method": "none"}
    if method == "bias":
        shift = float(np.mean(predict(model, xm) - predict(model, xs)))
        return {"method": "bias", "bias": shift}
    if method == "spectral offset":
        return {"method": "spectral offset", "offset": (xm - xs).mean(axis=0)}
    if method == "PDS":
        parts = []
        for j in range(xm.shape[1]):
            lo, hi = max(0, j - window), min(xm.shape[1], j + window + 1)
            a, b = xs[:, lo:hi], xm[:, j]
            p = PLSRegression(min(ncomp, len(a) - 1, hi - lo), scale=False).fit(a, b)
            parts.append((lo, hi, p))
        return {"method": "PDS", "parts": parts}
    raise ValueError(f"Unknown transfer method: {method}")


def apply(tf, model, x):
    if tf["method"] == "spectral offset":
        x = x + tf["offset"]
    elif tf["method"] == "PDS":
        x = np.column_stack([p.predict(x[:, lo:hi]).ravel() for lo, hi, p in tf["parts"]])
    y = predict(model, x)
    if tf["method"] == "bias":
        y = y + tf["bias"]
    return y
