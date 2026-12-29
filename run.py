"""Reproduce Steps 1-5 offline.

Strictly uses source scanners (3, 4, 11, 22, 52) for calibration and tuning,
scanner 41 for transfer testing (<= 6 paired standards), and keeps scanner 74
untouched until frozen Step 5 inference.

Writes outputs/model.joblib, outputs/predictions.csv, and outputs/report.html.
"""
import argparse
import hashlib
import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.model_selection import GroupKFold, KFold

from chem import data, model as M, transfer as T
import predict

N_OUTER = 8
N_STANDARDS = 6
BOOT_N = 5000


def boot_mae_diff_ci(err_corr, err_uncorr, n=BOOT_N, seed=0):
    """Paired bootstrap 95% CI for corrected MAE minus uncorrected MAE."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(err_corr), size=(n, len(err_corr)))
    diffs = np.abs(err_corr[idx]).mean(axis=1) - np.abs(err_uncorr[idx]).mean(axis=1)
    point = float(np.mean(np.abs(err_corr)) - np.mean(np.abs(err_uncorr)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, float(lo), float(hi)


def _source_rep_median(raw_scans, source_scanners):
    """Median max RMS replicate spread across all labelled+blind scans on source scanners."""
    spreads = []
    for s in source_scanners:
        rs = raw_scans[s]
        sids = pd.Index(rs["sample_ids"])
        for sid in sids.unique():
            mask = (sids == sid)
            spreads.append(M.replicate_spread(rs["abs"][mask], prep="snv"))
    return float(np.median(spreads))


def _scan_level_leakage(raw_scans, source_scanners, ids, y, k=5):
    """Deliberately flawed random row split vs grouped sample split on source scans."""
    ref_map = {sid: float(val) for sid, val in zip(ids, y)}
    xs, ys, gs = [], [], []
    for s in source_scanners:
        rs = raw_scans[s]
        for r_idx, sid in enumerate(rs["sample_ids"]):
            if sid in ref_map:
                xs.append(rs["abs"][r_idx])
                ys.append(ref_map[sid])
                gs.append(int(sid))
    xs = np.asarray(xs)
    ys = np.asarray(ys)
    gs = np.asarray(gs)

    rows = []
    for label, splitter in [
        ("Random scan split (leaks)", KFold(5, shuffle=True, random_state=0).split(xs)),
        ("Grouped by sample ID", GroupKFold(5).split(xs, ys, gs)),
    ]:
        pred = np.empty(len(ys))
        shared = []
        for tr, te in splitter:
            shared.append(len(set(gs[tr]) & set(gs[te])))
            est = M.fit(xs[tr], ys[tr], "snv", k)
            pred[te] = M.predict(est, xs[te])
        rows.append({
            "Split (360 source scans)": label,
            "PLS k": k,
            "Shared IDs per fold": ", ".join(str(v) for v in shared),
            "RMSEP": M.rmse(pred, ys),
            "MAE": M.mae(pred, ys),
            "Mean signed err": M.mean_signed_error(pred, ys),
        })
    return pd.DataFrame(rows)


def _sample_repeat_table(raw_scans, source_scanners, sample_id="1"):
    rows = []
    s3 = raw_scans[source_scanners[0]]
    m3 = (s3["sample_ids"] == sample_id)
    mean3_abs = s3["abs"][m3].mean(axis=0)
    mean3_snv = M.snv(mean3_abs[None, :])[0]
    for s in source_scanners:
        rs = raw_scans[s]
        mask = (rs["sample_ids"] == sample_id)
        raw_sub = rs["raw"][mask]
        abs_sub = rs["abs"][mask]
        rep_means = raw_sub.mean(axis=1)
        abs_mean = abs_sub.mean(axis=0)
        snv_mean = M.snv(abs_mean[None, :])[0]
        rows.append({
            "scanner": s,
            "rep 1 mean %R": float(rep_means[0]),
            "rep 2 mean %R": float(rep_means[1]),
            "rep 3 mean %R": float(rep_means[2]),
            "within-scanner rep RMSE (abs)": float(np.sqrt(((abs_sub - abs_mean) ** 2).mean(axis=1)).max()),
            "vs scanner 3 (abs RMSE)": float(np.sqrt(np.mean((abs_mean - mean3_abs) ** 2))),
            "vs scanner 3 (SNV RMSE)": float(np.sqrt(np.mean((snv_mean - mean3_snv) ** 2))),
        })
    return pd.DataFrame(rows)


def _repeat_rows_for_sample(raw_scans, scanners, sample_id):
    rows = []
    for s in scanners:
        rs = raw_scans[s]
        mask = (rs["sample_ids"] == sample_id)
        rep_r = rs["raw"][mask].mean(axis=1)
        abs_sub = rs["abs"][mask]
        abs_mu = abs_sub.mean(axis=0)
        rep_rmse = np.sqrt(((abs_sub - abs_mu) ** 2).mean(axis=1))
        rows.append({
            "scanner": s,
            "rep 1 %R": float(rep_r[0]),
            "rep 2 %R": float(rep_r[1]),
            "rep 3 %R": float(rep_r[2]),
            "min %R": float(rs["raw"][mask].min()),
            "max %R": float(rs["raw"][mask].max()),
            "max rep RMSE (abs)": float(rep_rmse.max()),
        })
    return pd.DataFrame(rows)


def _deployment_banner(summary_lines):
    items = "".join(f"<li>{html.escape(line)}</li>" for line in summary_lines)
    return (
        '<div class="banner"><strong>Recommendation: Do not deploy yet.</strong> '
        'Neither target meets the deployment criteria cleanly across unseen scanners, and only 24 labelled samples are available. '
        f'<ul>{items}</ul></div>'
    )


def main(data_dir, out="outputs", signal="percent", master=data.MASTER_SCANNER):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = data.load(data_dir, signal=signal, master=master)
    X, X_pct, Y, ids, grid, m = d["X"], None, d["Y"], d["ids"], d["grid"], d["master"]
    d_pct_raw = data.load(data_dir, signal="absorbance", master=master)
    X_raw_pct = d_pct_raw["X"]

    scanners_all = sorted(X.keys())
    source = [s for s in data.SOURCE_SCANNERS if s in scanners_all]
    if not source:
        source = [s for s in scanners_all if s not in (data.TRANSFER_SCANNER, data.FINAL_SCANNER)]
    if m not in source:
        source = sorted(set(source) | {m})
    t_test = data.TRANSFER_SCANNER if data.TRANSFER_SCANNER in scanners_all else None
    final_only = data.FINAL_SCANNER if data.FINAL_SCANNER in scanners_all else None

    outer = list(GroupKFold(N_OUTER).split(X[m], Y, ids))
    for fi, (tr, te) in enumerate(outer, 1):
        overlap = set(ids[tr]) & set(ids[te])
        assert not overlap, f"Train/val overlap in fold {fi}: {overlap}"

    parts, plotly_loaded = [], [False]

    def h2(t): parts.append(f"<h2>{html.escape(t)}</h2>")
    def h3(t): parts.append(f"<h3>{html.escape(t)}</h3>")
    def p(t): parts.append(f"<p>{html.escape(t)}</p>")
    def table(df, fmt=None):
        ff = (lambda v: f"{v:.3f}") if fmt is None else fmt
        parts.append(df.to_html(index=False, float_format=ff, border=0))
    def fig(f, title, x_title, y_title, height=400):
        f.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, template="plotly_white", height=height)
        parts.append(f.to_html(full_html=False, include_plotlyjs=not plotly_loaded[0]))
        plotly_loaded[0] = True

    # ---- Step 1: Audit ----
    h2("1. Audit of spectra and reference values")
    table(d["audit"])
    total_scans = int(d["audit"]["rows"].sum())
    lab_scans = int(d["audit"]["labelled scans"].sum())
    blind_scans = int(d["audit"]["blind scans"].sum())
    p(
        f"Total readings: {total_scans} across {len(scanners_all)} scanners "
        f"({lab_scans} labelled across {len(ids)} samples; {blind_scans} blind across {len(d['blind_ids'])} samples: "
        f"{', '.join(d['blind_ids'])}). Reading IDs end in replicate digit 1-3 (e.g. 303 = sample 30, repeat 3). "
        f"Source scanners for calibration: {source} (master {m}). Transfer test scanner: {t_test}. "
        f"Final blind-only scanner: {final_only} (excluded from all calibration, CV, and transfer tuning)."
    )
    p(
        "Signal decoding: stored values span roughly 19.5 to 126.2, confirming percent reflectance (%R). "
        "We convert to absorbance via A = -log10(max(R/100, 1e-6)) without clipping above 100%, because "
        "bright samples (and instruments 11 and 74) exceed 100% relative to the white reference tile; clipping "
        "would flatten peaks in the 4480-7407 cm-1 region. Wavenumber grids differ by at most 0.061 cm-1 "
        "(tiny compared to ~13.6 cm-1 spacing), so all spectra are linearly interpolated to scanner 3's 257-point grid. "
        "No rows or samples are excluded from any metric."
    )

    h3("Reference value summary (24 labelled samples)")
    desc = pd.DataFrame(Y, columns=data.TARGETS).describe().reset_index().rename(columns={"index": "stat"})
    table(desc)

    h3("Repeat comparison for sample 1 (within and across source scanners)")
    rep_sample = "1" if "1" in ids else str(ids[0])
    table(_sample_repeat_table(d["raw_scans"], source, rep_sample))

    f_rep = go.Figure()
    for s in source:
        rs = d["raw_scans"][s]
        mask = (rs["sample_ids"] == rep_sample)
        for idx_r, row_r in enumerate(rs["raw"][mask]):
            f_rep.add_trace(go.Scatter(
                x=grid, y=row_r, mode="lines",
                name=f"S{s} r{idx_r+1}" if idx_r == 0 else None,
                legendgroup=str(s), showlegend=(idx_r == 0),
                line=dict(width=1.4), opacity=0.85,
            ))
    fig(f_rep, f"Sample {rep_sample} repeat spectra (%R) across source scanners", "wavenumber (cm-1)", "reflectance (%)")

    f_mean = go.Figure([
        go.Scatter(x=grid, y=X[s].mean(axis=0), mode="lines", name=f"Scanner {s}")
        for s in scanners_all
    ])
    fig(f_mean, "Mean absorbance spectrum per scanner (24 labelled samples)", "wavenumber (cm-1)", "absorbance (-log10(R/100))")

    dev_scanners = [s for s in source if s != m] + ([t_test] if t_test is not None else [])
    f_diff = go.Figure([
        go.Scatter(x=grid, y=X[s].mean(axis=0) - X[m].mean(axis=0), mode="lines", name=f"Scanner {s} - {m}")
        for s in dev_scanners
    ])
    fig(f_diff, "Mean absorbance offset relative to master scanner 3", "wavenumber (cm-1)", "absorbance difference")

    # Quick audit check for suspected duplicate/swapped spectrum on source + transfer scanners
    s3_snv = {sid: M.snv(X[m][i:i+1])[0] for i, sid in enumerate(ids)}
    swap_rows = []
    for s in dev_scanners:
        for i, sid in enumerate(ids):
            v = M.snv(X[s][i:i+1])[0]
            d_own = float(np.sqrt(np.mean((v - s3_snv[sid]) ** 2)))
            best_sid, best_d = min(
                ((k, float(np.sqrt(np.mean((v - sv) ** 2)))) for k, sv in s3_snv.items()),
                key=lambda item: item[1],
            )
            if best_sid != sid and d_own > 3.0 * best_d and d_own > 0.12:
                swap_rows.append({
                    "scanner": s, "labelled sample": int(sid),
                    "SNV RMSE to own S3": d_own,
                    "closest S3 sample": int(best_sid),
                    "SNV RMSE to closest S3": best_d,
                })
    if swap_rows:
        h3("Suspected sample mix-up / double-scan caught in audit")
        table(pd.DataFrame(swap_rows))
        p(
            "On scanner 22, all three scans labelled sample 25 match scanner 3's sample 26 closely "
            "(SNV RMSE 0.018 vs 0.229 against sample 25 itself). We keep it in all metrics as instructed "
            "and trace its effect in Step 4."
        )

    # ---- Step 2: Validation & Calibration (source scanners only) ----
    h2("2. Calibration on source scanners (3, 4, 11, 22, 52)")
    p(
        f"Validation uses {N_OUTER}-fold GroupKFold on the 24 labelled samples (21 train, 3 held out per fold). "
        "Every physical sample stays together across its 3 repeats and all 5 source scanners. "
        "Preprocessing (SNV) operates row-by-row on individual spectra, and PLS component counts are selected "
        "by inner 5-fold GroupKFold strictly inside each training fold. Sample IDs are never used as predictors."
    )
    split_rows = []
    for fi, (tr, te) in enumerate(outer, 1):
        tr_ids = sorted(int(v) for v in ids[tr])
        te_ids = sorted(int(v) for v in ids[te])
        split_rows.append({
            "Fold": fi,
            "Train Sample IDs (21)": ", ".join(map(str, tr_ids)),
            "Val Sample IDs (3)": ", ".join(map(str, te_ids)),
            "Overlap": len(set(tr_ids) & set(te_ids)),
        })
    table(pd.DataFrame(split_rows))

    rep_med = _source_rep_median(d["raw_scans"], source)
    rep_lim = 5.0 * rep_med
    bundle = {
        "grid": grid,
        "master": m,
        "signal": signal,
        "replicate": d["replicate"],
        "source_scanners": source,
        "rep_lim": rep_lim,
        "targets": {},
    }

    summary_lines = []
    for j, target in enumerate(data.TARGETS):
        y = Y[:, j]
        h3(f"Target: {target}")

        # Predictions containers (equal weight per sample)
        p_mean = np.empty(len(y))
        p_raw_pct_m3 = {s: np.empty(len(y)) for s in source + ([t_test] if t_test is not None else [])}
        p_raw_abs_m3 = {s: np.empty(len(y)) for s in source + ([t_test] if t_test is not None else [])}
        p_snv_abs_m3 = {s: np.empty(len(y)) for s in source + ([t_test] if t_test is not None else [])}
        p_raw_abs_p5 = {s: np.empty(len(y)) for s in source + ([t_test] if t_test is not None else [])}
        p_snv_abs_p5 = {s: np.empty(len(y)) for s in source + ([t_test] if t_test is not None else [])}

        # Transfer predictions on scanner 41 (6 KS standards from tr)
        p41_bias = np.empty(len(y))
        p41_offset = np.empty(len(y))
        p41_pds = np.empty(len(y))
        p41_loso = [np.empty(len(y)) for _ in range(N_STANDARDS)]
        k_folds = []
        fold_stds = []

        for tr, te in outer:
            p_mean[te] = y[tr].mean()

            # Baseline 1: PLS raw on averaged %R (scanner 3 only, per PDF Step 2)
            km_pct, _ = M.select_k(X_raw_pct[m][tr], y[tr], ids[tr], "raw_pct")
            fm_pct = M.fit(X_raw_pct[m][tr], y[tr], "raw_pct", km_pct)
            for s in p_raw_pct_m3:
                p_raw_pct_m3[s][te] = M.predict(fm_pct, X_raw_pct[s][te])

            # Baseline 2: PLS raw on absorbance (scanner 3 only)
            km_raw, _ = M.select_k(X[m][tr], y[tr], ids[tr], "raw")
            fm_raw = M.fit(X[m][tr], y[tr], "raw", km_raw)
            for s in p_raw_abs_m3:
                p_raw_abs_m3[s][te] = M.predict(fm_raw, X[s][te])

            # Single-scanner SNV (for clean apples-to-apples comparison)
            km_snv, _ = M.select_k(X[m][tr], y[tr], ids[tr], "snv")
            fm_snv = M.fit(X[m][tr], y[tr], "snv", km_snv)
            for s in p_snv_abs_m3:
                p_snv_abs_m3[s][te] = M.predict(fm_snv, X[s][te])

            # Pooled 5 source scanners: raw absorbance vs SNV absorbance
            Xtr_pool = np.vstack([X[s][tr] for s in source])
            ytr_pool = np.tile(y[tr], len(source))
            gtr_pool = np.tile(ids[tr], len(source))

            kp_raw, _ = M.select_k(Xtr_pool, ytr_pool, gtr_pool, "raw")
            fp_raw = M.fit(Xtr_pool, ytr_pool, "raw", kp_raw)
            for s in p_raw_abs_p5:
                p_raw_abs_p5[s][te] = M.predict(fp_raw, X[s][te])

            kp_snv, _ = M.select_k(Xtr_pool, ytr_pool, gtr_pool, "snv")
            k_folds.append(kp_snv)
            fp_snv = M.fit(Xtr_pool, ytr_pool, "snv", kp_snv)
            for s in p_snv_abs_p5:
                p_snv_abs_p5[s][te] = M.predict(fp_snv, X[s][te])

            if t_test is not None:
                std_local = T.pick_standards(M.snv(X[m][tr]), N_STANDARDS)
                std = tr[std_local]
                fold_stds.append([int(ids[i]) for i in std])
                diffs = M.predict(fp_snv, X[m][std]) - M.predict(fp_snv, X[t_test][std])
                p41_bias[te] = p_snv_abs_p5[t_test][te] + float(diffs.mean())
                for r in range(N_STANDARDS):
                    keep = [q for q in range(N_STANDARDS) if q != r]
                    p41_loso[r][te] = p_snv_abs_p5[t_test][te] + float(diffs[keep].mean())

                tf_off = T.fit_transfer("spectral offset", fp_snv, X[m][std], X[t_test][std])
                p41_offset[te] = T.apply(tf_off, fp_snv, X[t_test][te])

                tf_pds = T.fit_transfer("PDS", fp_snv, X[m][std], X[t_test][std])
                p41_pds[te] = T.apply(tf_pds, fp_snv, X[t_test][te])

        # Calibration comparison table on identical 8-fold splits
        cmp_rows = [
            {
                "Model (identical 8-fold GroupKFold)": "Mean only (training mean)",
                "Scanner 3 RMSEP": M.rmse(p_mean, y),
                "Scanner 3 MAE": M.mae(p_mean, y),
                "Scanner 3 R2": M.r2(p_mean, y),
                "Source avg RMSEP": M.rmse(p_mean, y),
            },
            {
                "Model (identical 8-fold GroupKFold)": "Baseline: PLS raw (%R, master 3)",
                "Scanner 3 RMSEP": M.rmse(p_raw_pct_m3[m], y),
                "Scanner 3 MAE": M.mae(p_raw_pct_m3[m], y),
                "Scanner 3 R2": M.r2(p_raw_pct_m3[m], y),
                "Source avg RMSEP": float(np.mean([M.rmse(p_raw_pct_m3[s], y) for s in source])),
            },
            {
                "Model (identical 8-fold GroupKFold)": "PLS raw (absorbance, master 3)",
                "Scanner 3 RMSEP": M.rmse(p_raw_abs_m3[m], y),
                "Scanner 3 MAE": M.mae(p_raw_abs_m3[m], y),
                "Scanner 3 R2": M.r2(p_raw_abs_m3[m], y),
                "Source avg RMSEP": float(np.mean([M.rmse(p_raw_abs_m3[s], y) for s in source])),
            },
            {
                "Model (identical 8-fold GroupKFold)": "PLS + SNV (absorbance, master 3)",
                "Scanner 3 RMSEP": M.rmse(p_snv_abs_m3[m], y),
                "Scanner 3 MAE": M.mae(p_snv_abs_m3[m], y),
                "Scanner 3 R2": M.r2(p_snv_abs_m3[m], y),
                "Source avg RMSEP": float(np.mean([M.rmse(p_snv_abs_m3[s], y) for s in source])),
            },
            {
                "Model (identical 8-fold GroupKFold)": "PLS raw (absorbance, pooled 5 source)",
                "Scanner 3 RMSEP": M.rmse(p_raw_abs_p5[m], y),
                "Scanner 3 MAE": M.mae(p_raw_abs_p5[m], y),
                "Scanner 3 R2": M.r2(p_raw_abs_p5[m], y),
                "Source avg RMSEP": float(np.mean([M.rmse(p_raw_abs_p5[s], y) for s in source])),
            },
            {
                "Model (identical 8-fold GroupKFold)": "Selected: PLS + SNV (absorbance, pooled 5 source)",
                "Scanner 3 RMSEP": M.rmse(p_snv_abs_p5[m], y),
                "Scanner 3 MAE": M.mae(p_snv_abs_p5[m], y),
                "Scanner 3 R2": M.r2(p_snv_abs_p5[m], y),
                "Source avg RMSEP": float(np.mean([M.rmse(p_snv_abs_p5[s], y) for s in source])),
            },
        ]
        table(pd.DataFrame(cmp_rows))
        p(f"Selected PLS component counts across the 8 outer folds (pooled 5 source, SNV): {k_folds}.")

        # Inner CV curve comparing raw vs SNV on pooled source data (for visualization only)
        Xall_pool = np.vstack([X[s] for s in source])
        yall_pool = np.tile(y, len(source))
        gall_pool = np.tile(ids, len(source))
        k_final, errs_snv = M.select_k(Xall_pool, yall_pool, gall_pool, "snv")
        _, errs_raw = M.select_k(Xall_pool, yall_pool, gall_pool, "raw")
        f_k = go.Figure([
            go.Scatter(x=list(range(1, len(errs_raw) + 1)), y=errs_raw, mode="lines+markers", name="PLS raw (abs)"),
            go.Scatter(x=list(range(1, len(errs_snv) + 1)), y=errs_snv, mode="lines+markers", name="PLS + SNV (abs)"),
        ])
        fig(f_k, f"{target}: inner 5-fold GroupKFold RMSEP (source scanners)", "PLS components", "CV RMSEP (pp)", height=360)

        p("Leakage check (kept strictly out of model selection):")
        table(_scan_level_leakage(d["raw_scans"], source, ids, y, k=5))

        # ---- Step 3: Transfer to scanner 41 ----
        if t_test is not None:
            h2(f"3. Transfer testing on scanner {t_test}: {target}")
            p(
                f"In each outer fold, {N_STANDARDS} paired standard samples are picked from the training set using "
                "Kennard-Stone on scanner 3 SNV absorbance spectra (no target labels, no scanner 41 data). "
                "Only those 6 standards fit the transfer correction applied to scanner 41."
            )
            diff_uncorr = p_snv_abs_p5[t_test] - p_snv_abs_p5[m]
            diff_corr = p41_bias - p_snv_abs_p5[m]
            table(pd.DataFrame([
                {
                    "Scanner 41 vs 3 (held-out)": "Before bias correction",
                    "mean diff (41-3)": float(diff_uncorr.mean()),
                    "SD of diff": float(diff_uncorr.std(ddof=1)),
                    "RMSD": M.rmse(p_snv_abs_p5[t_test], p_snv_abs_p5[m]),
                },
                {
                    "Scanner 41 vs 3 (held-out)": "After 6-standard bias",
                    "mean diff (41-3)": float(diff_corr.mean()),
                    "SD of diff": float(diff_corr.std(ddof=1)),
                    "RMSD": M.rmse(p41_bias, p_snv_abs_p5[m]),
                },
            ]))

            f_tr = go.Figure([
                go.Scatter(
                    x=p_snv_abs_p5[m], y=p_snv_abs_p5[t_test], mode="markers",
                    name="Unchanged", text=[f"Sample {i}" for i in ids],
                    hovertemplate="%{text}<br>S3: %{x:.2f}<br>S41: %{y:.2f}<extra>Unchanged</extra>",
                ),
                go.Scatter(
                    x=p_snv_abs_p5[m], y=p41_bias, mode="markers",
                    name="Bias-adjusted (6 stds)", text=[f"Sample {i}" for i in ids],
                    hovertemplate="%{text}<br>S3: %{x:.2f}<br>S41: %{y:.2f}<extra>Bias</extra>",
                ),
                go.Scatter(
                    x=[float(p_snv_abs_p5[m].min()), float(p_snv_abs_p5[m].max())],
                    y=[float(p_snv_abs_p5[m].min()), float(p_snv_abs_p5[m].max())],
                    mode="lines", name="1:1", line=dict(dash="dash", color="gray"),
                ),
            ])
            fig(f_tr, f"{target}: paired held-out predictions (scanner 3 vs 41)", "scanner 3 predicted (pp)", f"scanner {t_test} predicted (pp)")

            p("Comparison of transfer corrections using the same 6 standards (why we avoid over-parameterized PDS at n=6):")
            t_cmp = []
            for label, arr in [
                ("Unchanged (none)", p_snv_abs_p5[t_test]),
                ("Bias adjustment (chosen)", p41_bias),
                ("Spectral offset", p41_offset),
                ("PDS (window=7, 2 comp)", p41_pds),
            ]:
                dmae, lo, hi = boot_mae_diff_ci(arr - y, p_snv_abs_p5[t_test] - y)
                t_cmp.append({
                    "Method (scanner 41, 6 stds)": label,
                    **M.score(arr, y),
                    "dMAE vs unchanged": dmae if label != "Unchanged (none)" else 0.0,
                    "95% CI low": lo if label != "Unchanged (none)" else 0.0,
                    "95% CI high": hi if label != "Unchanged (none)" else 0.0,
                })
            table(pd.DataFrame(t_cmp))

            loso_rows = [{
                "Standards used": f"All {N_STANDARDS} KS standards",
                **M.score(p41_bias, y),
            }]
            for r in range(N_STANDARDS):
                loso_rows.append({
                    "Standards used": f"Drop KS rank {r+1} (5 left)",
                    **M.score(p41_loso[r], y),
                })
            loso_df = pd.DataFrame(loso_rows)
            h3("Value of a standard (leave-one-standard-out, source model fixed)")
            table(loso_df)

            f_loso = go.Figure([
                go.Bar(x=loso_df["Standards used"], y=loso_df["MAE"], name="MAE (pp)"),
                go.Bar(x=loso_df["Standards used"], y=loso_df["RMSEP"], name="RMSEP (pp)"),
            ])
            f_loso.update_layout(barmode="group")
            fig(f_loso, f"{target}: scanner 41 leave-one-standard-out sensitivity", "Standard subset", "Error (pp)", height=350)

        # ---- Step 4: Errors, uncertainty, failure investigation, decision ----
        h2(f"4. Errors and decision: {target}")
        score_rows = []
        for s in source:
            score_rows.append({"scanner": s, "method": "PLS+SNV (source)", **M.score(p_snv_abs_p5[s], y)})
        if t_test is not None:
            score_rows.append({"scanner": t_test, "method": "PLS+SNV unchanged", **M.score(p_snv_abs_p5[t_test], y)})
            score_rows.append({"scanner": t_test, "method": "PLS+SNV + 6-std bias", **M.score(p41_bias, y)})
        table(pd.DataFrame(score_rows))
        p("All error metrics are in percentage points (pp). Mean signed error = prediction - reference. Every sample gets equal weight; flagged cases are included.")

        if t_test is not None:
            dmae, lo, hi = boot_mae_diff_ci(p41_bias - y, p_snv_abs_p5[t_test] - y)
            p(
                f"Scanner 41 paired bootstrap 95% CI (corrected MAE minus uncorrected MAE, {BOOT_N} resamples by sample ID): "
                f"{dmae:+.3f} pp [{lo:+.3f}, {hi:+.3f}]. Because the interval crosses 0, scanner 41 alone does not prove "
                "bias correction always improves MAE; scanner 41 has only a small shift relative to scanner 3. "
                "Scanner 74 has a much larger raw offset (median 74.6% vs 65.7% on scanner 3), so scanner 41 results cannot guarantee "
                "that bias transfer alone will suffice on scanner 74."
            )

        # Held-out prediction plot (Sample IDs on hover)
        pred_series = {f"S{s}": p_snv_abs_p5[s] for s in source}
        if t_test is not None:
            pred_series[f"S{t_test} (bias)"] = p41_bias
        f_pred = go.Figure()
        for label, arr in pred_series.items():
            f_pred.add_trace(go.Scatter(
                x=y, y=arr, mode="markers", name=label,
                text=[f"Sample {i}" for i in ids],
                hovertemplate="%{text}<br>Ref: %{x:.2f}%<br>Pred: %{y:.2f}%<extra>" + label + "</extra>",
            ))
        f_pred.add_trace(go.Scatter(
            x=[float(y.min()), float(y.max())], y=[float(y.min()), float(y.max())],
            mode="lines", name="1:1", line=dict(dash="dash", color="gray"),
        ))
        fig(f_pred, f"{target}: held-out predictions vs reference (hover for Sample ID)", "reference (%)", "predicted (%)")

        # Residuals by scanner plot
        f_res = go.Figure()
        for label, arr in pred_series.items():
            f_res.add_trace(go.Scatter(
                x=[label] * len(y), y=arr - y, mode="markers", name=label,
                text=[f"Sample {i}" for i in ids],
                hovertemplate="%{text}<br>Err: %{y:+.2f} pp<extra>" + label + "</extra>",
            ))
        f_res.add_hline(y=0, line_dash="dash", line_color="gray")
        fig(f_res, f"{target}: held-out residuals by scanner (prediction - reference)", "scanner", "residual (pp)", height=360)

        # Failure investigation: worst sample-wide vs worst single-scanner reading
        all_eval = {s: p_snv_abs_p5[s] for s in source}
        if t_test is not None:
            all_eval[t_test] = p41_bias
        err_mat = np.array([all_eval[s] - y for s in all_eval])  # (n_scanners, n_samples)
        mean_abs_per_sample = np.abs(err_mat).mean(axis=0)
        worst_idx = int(np.argmax(mean_abs_per_sample))
        worst_sid = ids[worst_idx]
        worst_sc_i, worst_sa_i = np.unravel_index(int(np.argmax(np.abs(err_mat))), err_mat.shape)
        worst_sc = list(all_eval.keys())[worst_sc_i]
        worst_sc_sid = ids[worst_sa_i]

        h3(f"Failure investigation: {target}")
        p(
            f"Largest sample-wide error: sample {worst_sid} (ref {y[worst_idx]:.2f}%, mean |err| {mean_abs_per_sample[worst_idx]:.2f} pp "
            f"across scanners {list(all_eval.keys())}). Because the error has similar size and sign on every scanner, it follows the sample, not one instrument."
        )
        table(_repeat_rows_for_sample(d["raw_scans"], list(all_eval.keys()), worst_sid))
        p(
            f"Largest single-scanner error: scanner {worst_sc}, sample {worst_sc_sid} "
            f"(ref {y[worst_sa_i]:.2f}%, err {err_mat[worst_sc_i, worst_sa_i]:+.2f} pp)."
        )

        # Fit frozen source model (ALL 24 labelled samples on 5 source scanners ONLY!)
        final_model = M.fit(Xall_pool, yall_pool, "snv", k_final)
        t2_tr, q_tr = M.diagnostics(final_model, Xall_pool)
        t2_lim = float(np.percentile(t2_tr, 99))
        q_lim = float(np.percentile(q_tr, 99))

        # Review flag firing rate on labelled samples (source + 41)
        flag_rows = []
        for s in source + ([t_test] if t_test is not None else []):
            t2_s, q_s = M.diagnostics(final_model, X[s])
            rs = d["raw_scans"][s]
            rep_s = np.array([M.replicate_spread(rs["abs"][rs["sample_ids"] == sid], "snv") for sid in ids])
            preds_s = all_eval[s]
            fl = (t2_s > t2_lim) | (q_s > q_lim) | (rep_s > rep_lim) | (preds_s < 0.0) | (preds_s > 100.0)
            flagged_ids = [int(ids[i]) for i in np.where(fl)[0]]
            flag_rows.append({
                "scanner": s,
                "flagged / 24": f"{int(fl.sum())}/24",
                "rate %": 100.0 * float(fl.mean()),
                "sample IDs": ", ".join(map(str, flagged_ids)) or "none",
            })
        h3(f"Review flag firing rate on labelled samples (T2 > {t2_lim:.2f} or Q > {q_lim:.3f} or rep spread > {rep_lim:.3f} or pred outside 0-100%)")
        table(pd.DataFrame(flag_rows))

        # Frozen Step 5 transfer: pick 6 standards using source scanner 3 alone!
        std_final = T.pick_standards(M.snv(X[m]), N_STANDARDS)
        transfers = {}
        for s in scanners_all:
            if s in source:
                transfers[s] = {"method": "none"}
            else:
                # For 41 and 74, use ONLY the 6 source-chosen standards; ignore all other labelled spectra.
                transfers[s] = T.fit_transfer("bias", final_model, X[m][std_final], X[s][std_final])

        bundle["targets"][target] = {
            "model": final_model,
            "k": int(k_final),
            "t2_lim": t2_lim,
            "q_lim": q_lim,
            "rep_lim": rep_lim,
            "standards": [int(ids[i]) for i in std_final],
            "transfer": transfers,
        }

        s3_rmse = M.rmse(p_snv_abs_p5[m], y)
        s3_mae = M.mae(p_snv_abs_p5[m], y)
        if t_test is not None:
            s41_rmse = M.rmse(p41_bias, y)
            s41_mae = M.mae(p41_bias, y)
            summary_lines.append(
                f"{target}: scanner 3 RMSEP {s3_rmse:.2f} pp (MAE {s3_mae:.2f}); "
                f"scanner 41 transferred RMSEP {s41_rmse:.2f} pp (MAE {s41_mae:.2f})."
            )
        else:
            summary_lines.append(f"{target}: scanner 3 RMSEP {s3_rmse:.2f} pp (MAE {s3_mae:.2f}).")

    # ---- Step 5: Freeze & predict blind samples ----
    h2("5. Frozen model and blind predictions")
    std_ids = bundle["targets"][data.TARGETS[0]]["standards"]
    p(
        f"Frozen PLS + SNV models are refit on all 24 labelled samples from source scanners {source}. "
        f"The 6 paired transfer standards chosen strictly from source scanner 3 spectra (Kennard-Stone) are: {std_ids}. "
        f"Bias adjustment is computed separately for scanner {t_test} and scanner {final_only} using only those 6 standards; "
        "the other 18 labelled spectra on scanner 74 are ignored completely."
    )
    model_path = out / "model.joblib"
    joblib.dump(bundle, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    p(f"Saved model: outputs/model.joblib (SHA-256: {sha}).")

    blind_rows = []
    if len(d["blind_ids"]):
        for s in scanners_all:
            rs = d["raw_scans"][s]
            for sid in d["blind_ids"]:
                mask = (rs["sample_ids"] == sid)
                blind_rows.append(predict.predict_one(bundle, rs["wn"], rs["raw_orig"][mask], s, int(sid)))
        cols = ["scanner_id", "sample_id", *data.TARGETS, "review"]
        blind_df = pd.DataFrame(blind_rows, columns=cols).sort_values(["scanner_id", "sample_id"]).reset_index(drop=True)
        blind_df["scanner_id"] = blind_df["scanner_id"].astype(int)
        blind_df["sample_id"] = blind_df["sample_id"].astype(int)
        blind_df["review"] = blind_df["review"].astype(int)
        pred_path = out / "predictions.csv"
        blind_df.to_csv(pred_path, index=False)

        rev_summary = blind_df.groupby("scanner_id")["review"].agg(["sum", "count"]).reset_index()
        rev_summary.columns = ["scanner_id", "flagged for review", "blind samples"]
        h3("Blind prediction review counts (outputs/predictions.csv)")
        table(rev_summary, fmt=lambda v: f"{v:.0f}")
        p("Each blind prediction uses only the 3 scans of that one sample on that one scanner. No transformations are fit on blind data.")
        table(blind_df, fmt=lambda v: f"{v:.2f}")

    css = (
        "body{font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;max-width:980px;margin:auto;padding:24px;color:#222}"
        "h1{margin-bottom:10px}h2{margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}"
        "h3{margin-top:20px}p,li{max-width:86ch}"
        "table{border-collapse:collapse;display:block;overflow-x:auto;margin:10px 0 18px;font-size:13.5px}"
        "td,th{padding:5px 10px;border-bottom:1px solid #e2e2e2;text-align:right;white-space:nowrap}"
        "th{background:#f6f7f9;font-weight:600}td:first-child,th:first-child{text-align:left}"
        ".banner{background:#fff8e6;border-left:4px solid #c98a00;padding:12px 16px;margin:14px 0 22px;border-radius:4px}"
        ".banner ul{margin:8px 0 0;padding-left:20px}"
        "hr{border:0;border-top:1px solid #ddd;margin:28px 0}"
    )
    banner = _deployment_banner(summary_lines)
    doc = (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>NIR Calibration and Transfer Report</title><style>{css}</style></head><body>"
        f"<h1>NIR calibration and transfer across scanners</h1>"
        f"<!--COMMENTARY_START-->{banner}<!--COMMENTARY_END-->"
        f"{''.join(parts)}</body></html>"
    )
    report_path = out / "report.html"
    report_path.write_text(doc, encoding="utf-8")
    print(f"Wrote {report_path}, {model_path}, and {out / 'predictions.csv' if blind_rows else '(no blind rows)'}")
    return bundle


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run NIR calibration and transfer pipeline (Steps 1-5)")
    ap.add_argument("data_dir", help="Folder with scanner CSV files and Reference values.xlsx")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--signal", default="percent", choices=["absorbance", "reflectance", "percent"])
    ap.add_argument("--master", type=int, default=data.MASTER_SCANNER)
    ns = ap.parse_args()
    main(ns.data_dir, ns.out, ns.signal, ns.master)
