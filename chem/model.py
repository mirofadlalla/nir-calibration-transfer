"""PLS calibration, preprocessing, metrics, and outlier diagnostics."""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold

MAX_PLS = 8


def snv(x):
    """Row-wise Standard Normal Variate. Fitted per spectrum, never across samples."""
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-12)


def preprocess(x, name):
    if name in ("raw", "raw_pct"):
        return x
    if name == "snv":
        return snv(x)
    raise ValueError(f"Unknown preprocessing: {name}")


def rmse(pred, ref):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(ref)) ** 2)))


def mae(pred, ref):
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(ref))))


def mean_signed_error(pred, ref):
    """Prediction minus reference, in percentage points."""
    return float(np.mean(np.asarray(pred) - np.asarray(ref)))


def r2(pred, ref):
    e = np.asarray(pred) - np.asarray(ref)
    denom = np.sum((np.asarray(ref) - np.mean(ref)) ** 2)
    return float(1.0 - np.sum(e ** 2) / denom) if denom > 0 else np.nan


def score(pred, ref):
    return {
        "RMSEP": rmse(pred, ref),
        "MAE": mae(pred, ref),
        "Mean signed err": mean_signed_error(pred, ref),
        "R2": r2(pred, ref),
    }


def fit(x, y, prep="snv", k=4):
    a = preprocess(x, prep)
    est = PLSRegression(n_components=k, scale=False).fit(a, y)
    return {"pls": est, "prep": prep, "k": int(k)}


def predict(model, x):
    return model["pls"].predict(preprocess(x, model["prep"])).ravel()


def select_k(x, y, groups, prep="snv", max_k=MAX_PLS, inner_folds=5):
    """Select PLS component count using grouped CV strictly inside the training set."""
    a = preprocess(x, prep)
    n_groups = len(np.unique(groups))
    n_splits = min(inner_folds, n_groups)
    cap = min(max_k, max(1, int(n_groups * (n_splits - 1) / n_splits) - 1))
    errs = []
    for k in range(1, cap + 1):
        pred = np.empty(len(y))
        for tr, va in GroupKFold(n_splits).split(a, y, groups):
            est = PLSRegression(n_components=k, scale=False).fit(a[tr], y[tr])
            pred[va] = est.predict(a[va]).ravel()
        errs.append(rmse(pred, y))
    best = min(errs)
    # Simplest component count within 2% of the lowest inner-CV RMSEP.
    chosen = next(i + 1 for i, e in enumerate(errs) if e <= 1.02 * best)
    return chosen, errs


def diagnostics(model, x):
    """Hotelling T2 and Q residual in the fitted PLS space."""
    p = model["pls"]
    xp = preprocess(x, model["prep"]) - p._x_mean
    t = xp @ p.x_rotations_
    q = ((xp - t @ p.x_loadings_.T) ** 2).sum(axis=1)
    tvar = p.x_scores_.var(axis=0, ddof=1)
    t2 = (t ** 2 / np.where(tvar > 1e-12, tvar, 1e-12)).sum(axis=1)
    return t2, q


def replicate_spread(scans_3xN, prep="snv"):
    """Max RMS distance of any single replicate from the 3-scan mean."""
    a = preprocess(scans_3xN, prep)
    mu = a.mean(axis=0, keepdims=True)
    return float(np.sqrt(((a - mu) ** 2).mean(axis=1)).max())
