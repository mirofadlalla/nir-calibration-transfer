"""Label-free blind inference on saved model.joblib.

Predicts one blind sample on one scanner at a time using only its three scans.
Never fits preprocessing or transfer parameters on blind data.
"""
import argparse
import numpy as np
import pandas as pd
import joblib
from chem import data, model as M, transfer as T


def _validate_and_align(wn, raw_scans, grid, signal, tol=1.0):
    """Check required channels exist and values are finite; interpolate to master grid."""
    wn = np.asarray(wn, dtype=float)
    raw = np.asarray(raw_scans, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(wn):
        raise ValueError(f"Expected 2D array with {len(wn)} channels, got shape {raw.shape}")
    if len(wn) != len(grid):
        raise ValueError(
            f"Missing spectral channel(s): expected {len(grid)} wavenumbers, got {len(wn)}"
        )
    if not np.isfinite(wn).all():
        raise ValueError("Missing or non-finite wavenumber values")
    order = np.argsort(wn)
    wn = wn[order]
    raw = raw[:, order]
    if np.max(np.abs(wn - grid)) > tol:
        raise ValueError(
            f"Wavenumber grid mismatch (max offset {np.max(np.abs(wn - grid)):.3f} cm-1 > {tol} cm-1); "
            "a required channel may be missing or shifted"
        )
    if not np.isfinite(raw).all():
        raise ValueError("Missing or non-finite reflectance reading in blind scans")
    dec = data.decode(raw, signal)
    return np.array([np.interp(grid, wn, r) for r in dec])


def predict_one(bundle, wn, raw_scans_3xN, scanner, sample_id):
    """Predict both targets for a single sample on one scanner from its scans alone."""
    scanner = int(scanner)
    sample_id = int(sample_id)
    aligned = _validate_and_align(wn, raw_scans_3xN, bundle["grid"], bundle["signal"])
    mean_spec = aligned.mean(axis=0, keepdims=True)
    rep_spread = M.replicate_spread(aligned, prep="snv")

    out = {"scanner_id": scanner, "sample_id": sample_id}
    review = 0
    for name, cfg in bundle["targets"].items():
        if scanner not in cfg["transfer"]:
            raise ValueError(f"Unknown scanner {scanner}; expected one of {sorted(cfg['transfer'])}")
        tf = cfg["transfer"][scanner]
        pred = float(T.apply(tf, cfg["model"], mean_spec)[0])
        xc = mean_spec + tf["offset"] if tf["method"] == "spectral offset" else mean_spec
        if tf["method"] == "PDS":
            xc = np.column_stack([p.predict(mean_spec[:, lo:hi]).ravel() for lo, hi, p in tf["parts"]])
        t2, q = M.diagnostics(cfg["model"], xc)
        flagged = (
            float(t2[0]) > cfg["t2_lim"]
            or float(q[0]) > cfg["q_lim"]
            or rep_spread > cfg["rep_lim"]
            or pred < 0.0
            or pred > 100.0
        )
        review |= int(flagged)
        out[name] = pred
    out["review"] = int(review)
    return out


def run(model_path, spectra_csv, out_csv, scanner=None, sample_ids_filter=None):
    """Run inference sample-by-sample on a scanner CSV and write predictions.csv."""
    bundle = joblib.load(model_path)
    scanner = int(scanner) if scanner is not None else data.scanner_id(spectra_csv)
    rids, wn, _, raw = data.read_spectra(spectra_csv, bundle["signal"])
    sids = data.sample_ids(rids, bundle["replicate"])
    wanted = {int(s) for s in sample_ids_filter} if sample_ids_filter is not None else None

    rows = []
    for sid in sorted(sids.unique(), key=int):
        sid_int = int(sid)
        if wanted is not None and sid_int not in wanted:
            continue
        mask = (sids == sid)
        rows.append(predict_one(bundle, wn, raw[mask], scanner, sid_int))

    cols = ["scanner_id", "sample_id", *data.TARGETS, "review"]
    df = pd.DataFrame(rows, columns=cols)
    df["scanner_id"] = df["scanner_id"].astype(int)
    df["sample_id"] = df["sample_id"].astype(int)
    df["review"] = df["review"].astype(int)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Predict TLC/SUM and Starch/SUM from saved model.joblib")
    p.add_argument("spectra", help="Path to a scanner CSV file")
    p.add_argument("--model", default="outputs/model.joblib")
    p.add_argument("--out", default="outputs/predictions.csv")
    p.add_argument("--scanner", type=int, help="Override scanner ID inferred from filename")
    p.add_argument("--samples", type=int, nargs="*", help="Optional sample IDs to predict")
    ns = p.parse_args()
    res = run(ns.model, ns.spectra, ns.out, ns.scanner, ns.samples)
    print(f"Wrote {len(res)} rows to {ns.out}")
