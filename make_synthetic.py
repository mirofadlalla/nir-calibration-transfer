"""Write invented spectra that copy only the header line of each real CSV (zip or folder)."""
import argparse, io, zipfile
from pathlib import Path
import numpy as np, pandas as pd

def header_lines(src):
    src = Path(src)
    if src.suffix == ".zip":
        z = zipfile.ZipFile(src)
        for n in z.namelist():
            if n.lower().endswith(".csv"):
                with z.open(n) as f:
                    yield Path(n).name, io.TextIOWrapper(f, "utf-8-sig").readline().rstrip("\r\n")
    else:
        for p in sorted(src.glob("*.csv")):
            with open(p, encoding="utf-8-sig") as f:
                yield p.name, f.readline().rstrip("\r\n")

def main(src, out, n=30, seed=0):
    rng = np.random.default_rng(seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    y = rng.uniform(0.1, 0.9, (n, 2))
    scatter = rng.normal(1, 0.04, n)[:, None]
    other = rng.normal(0, 1, n)[:, None]
    for name, head in header_lines(src):
        cells = head.split(",")
        wn = np.array([float(c) for c in cells[1:] if c.strip()])
        band = lambda c, w: np.exp(-0.5 * ((wn - c) / w) ** 2)
        x = (0.3 + 0.00004 * (wn - wn.min()) + 0.25 * y[:, :1] * band(5800, 180)
             + 0.20 * y[:, 1:] * band(4750, 220) + 0.05 * other * band(5200, 300))
        shift, gain, off = rng.normal(0, 3), rng.normal(1, 0.03), rng.normal(0, 0.02)
        x = np.array([np.interp(wn + shift, wn, r) for r in x])
        x = gain * scatter * x + off + rng.normal(0, 0.0015, x.shape)
        tail = "," if not cells[-1].strip() else ""
        rows = [f"{i+1}{k}," + ",".join(f"{v:.6f}" for v in 100 * 10 ** -(r + rng.normal(0, 0.001, r.shape))) + tail
                for i, r in enumerate(x) for k in (1, 2, 3)]
        (out / name).write_text("\n".join([head] + rows) + "\n")
    ref = pd.DataFrame({"Sample ID": np.arange(1, n + 1),
                        "TLC/SUM": y[:, 0] + rng.normal(0, 0.01, n),
                        "Starch/SUM": y[:, 1] + rng.normal(0, 0.01, n)})
    ref = ref.drop(index=[2, 6, 11, 17, 23, 28])   # unlabelled, like blind samples
    ref.to_excel(out / "Reference values.xlsx", sheet_name="References", index=False)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("headers_from"); a.add_argument("--out", default="synthetic_data")
    ns = a.parse_args(); main(ns.headers_from, ns.out)
