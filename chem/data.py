"""Load, decode, align, and audit NIR spectra and reference values."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

TARGETS = ["TLC/SUM", "Starch/SUM"]
SOURCE_SCANNERS = [3, 4, 11, 22, 52]
MASTER_SCANNER = 3
TRANSFER_SCANNER = 41
FINAL_SCANNER = 74


def scanner_id(path):
    m = re.search(r"(\d+)(?!.*\d)", Path(path).stem)
    if not m:
        raise ValueError(f"Could not read integer scanner ID from filename: {path}")
    return int(m.group(1))


def decode(x, signal):
    """Convert stored readings to reflectance or absorbance.

    Values above 100% reflectance are kept unclipped so high-reflectance peaks
    are not flattened; -log10(R/100) simply produces slightly negative absorbance.
    """
    if signal == "absorbance":
        return x
    if signal == "reflectance":
        return -np.log10(np.clip(x, 1e-6, None))
    if signal == "percent":
        return -np.log10(np.clip(x / 100.0, 1e-6, None))
    raise ValueError(f"Unknown signal mode: {signal}")


def read_spectra(path, signal="percent"):
    """Read one scanner CSV and return (reading_ids, wavenumbers, decoded, raw)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    keep = [c for c in df.columns if str(c).strip() and not str(c).startswith("Unnamed")]
    df = df.loc[:, keep]
    ids = df.iloc[:, 0].to_numpy()
    wn = np.array(df.columns[1:], dtype=float)
    raw = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    order = np.argsort(wn)
    wn = wn[order]
    raw = raw[:, order]
    return ids, wn, decode(raw, signal), raw


def clean_id(v):
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else str(f)
    except (ValueError, TypeError):
        return str(v).strip()


def has_replicate_digit(ids):
    """True if every ID is <sample><1|2|3> and each sample has replicates 1, 2, 3."""
    groups = {}
    for i in map(clean_id, ids):
        if not (i.isdigit() and len(i) > 1):
            return False
        groups.setdefault(i[:-1], []).append(i[-1])
    return bool(groups) and all(sorted(v) == ["1", "2", "3"] for v in groups.values())


def sample_ids(ids, replicate_digit):
    cleaned = [clean_id(i) for i in ids]
    if replicate_digit:
        if not all(i.isdigit() and len(i) > 1 for i in cleaned):
            raise ValueError("Expected IDs formatted as <sample_id><repeat_digit>")
        cleaned = [i[:-1] for i in cleaned]
    return pd.Index(cleaned)


def load(data_dir, signal="percent", master=MASTER_SCANNER):
    """Load all scanner CSVs and Reference values.xlsx, align grids, and build audit info."""
    data_dir = Path(data_dir)
    files = {scanner_id(p): p for p in sorted(data_dir.glob("*.csv"))}
    if not files:
        raise ValueError(f"No CSV files found in {data_dir}")
    master = master if master is not None else min(files)
    if master not in files:
        raise ValueError(f"Master scanner {master} not found; available: {sorted(files)}")

    xlsx = next((p for p in data_dir.glob("*.xlsx") if not p.name.startswith("~$")), None)
    if xlsx is None:
        raise ValueError(f"No reference workbook (.xlsx) found in {data_dir}")
    refs = pd.read_excel(xlsx)
    refs.index = refs["Sample ID"].map(clean_id)
    if refs.index.duplicated().any():
        raise ValueError("Duplicate Sample ID in reference workbook")

    parsed = {s: read_spectra(p, signal) for s, p in sorted(files.items())}
    grid = parsed[master][1]
    found = {has_replicate_digit(v[0]) for v in parsed.values()}
    if len(found) > 1:
        raise ValueError("Scanner files do not share the same ID layout")
    replicate = found.pop()

    spectra, raw_scans, audit = {}, {}, []
    for s, (rids, wn, x_dec, x_raw) in parsed.items():
        clean_rids = pd.Index([clean_id(i) for i in rids])
        sids = sample_ids(clean_rids, replicate)
        bad = ~np.isfinite(x_dec).all(axis=1)
        x_aligned = np.array([
            np.interp(grid, wn[np.isfinite(r)], r[np.isfinite(r)]) for r in x_dec
        ])
        raw_aligned = np.array([
            np.interp(grid, wn[np.isfinite(r)], r[np.isfinite(r)]) for r in x_raw
        ])
        frame = pd.DataFrame(x_aligned, index=sids)
        mean_df = frame.groupby(level=0).mean()
        spectra[s] = mean_df
        raw_scans[s] = {
            "reading_ids": clean_rids.to_numpy(),
            "sample_ids": sids.to_numpy(),
            "wn": wn,
            "abs": x_aligned,
            "raw": raw_aligned,
            "raw_orig": x_raw,
        }

        labelled_mask = sids.isin(refs.dropna(subset=TARGETS).index)
        n_gt100 = int((x_raw > 100).any(axis=1).sum()) if signal == "percent" else 0
        odd_txt = "none"
        if replicate:
            dist = np.sqrt(((frame - mean_df.loc[frame.index]) ** 2).mean(axis=1))
            odd = sorted(dist[dist > 5 * dist.median()].index.unique(), key=int)
            odd_txt = ", ".join(odd) or "none"

        audit.append({
            "scanner": s,
            "file": files[s].name,
            "rows": len(sids),
            "channels": len(wn),
            "labelled scans": int(labelled_mask.sum()),
            "blind scans": int((~labelled_mask).sum()),
            "missing cells": int((~np.isfinite(x_raw)).sum()),
            "duplicate IDs": int(clean_rids.duplicated().sum()),
            "raw min": float(np.nanmin(x_raw)),
            "raw median": float(np.nanmedian(x_raw)),
            "raw max": float(np.nanmax(x_raw)),
            "scans > 100%": n_gt100,
            "max grid offset (cm-1)": float(np.max(np.abs(wn - grid))) if len(wn) == len(grid) else np.nan,
            "odd replicate sample IDs": odd_txt,
        })

    common = sorted(
        set(refs.dropna(subset=TARGETS).index).intersection(*[f.index for f in spectra.values()]),
        key=int,
    )
    if len(common) < 10:
        raise ValueError(f"Only {len(common)} labelled samples join across all scanners; check IDs with check_ids.py")
    present = set.intersection(*[set(f.index) for f in spectra.values()])
    blind = sorted(present - set(refs.dropna(subset=TARGETS, how="all").index), key=int)

    return {
        "replicate": replicate,
        "grid": grid,
        "master": master,
        "ids": np.array(common),
        "blind_ids": np.array(blind),
        "X": {s: f.loc[common].to_numpy() for s, f in spectra.items()},
        "Xblind": {s: f.loc[blind].to_numpy() for s, f in spectra.items()},
        "Y": refs.loc[common, TARGETS].to_numpy(float),
        "raw_scans": raw_scans,
        "audit": pd.DataFrame(audit),
    }
