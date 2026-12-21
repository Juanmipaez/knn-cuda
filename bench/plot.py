#!/usr/bin/env python3
"""Plots from results/sweep.csv -> docs/img/*.png.

  time_vs_k.png       total time vs k, one line per implementation (log y)
  speedup.png         speedup over the single-thread CPU reference, per k
  thread_scaling.png  OpenMP time/speedup vs threads, with the ideal line
  launch_heatmap.png  CUDA v0 total time over blocks x threads
  gpu_variants.png    v0 -> v1 -> v2 (own GEMM) -> v2 (cuBLAS): total time vs k

With results/full.csv (full 80/20 split, see run_benchmarks.py --sweep full*) also:
  full_accuracy_vs_k.png  accuracy vs k on the full split (v2 cuBLAS), with the 20k x 20k points for contrast
  full_time.png           total time per implementation at k=3 on the full split, speedups labelled

Every number comes from the CSV; nothing is typed in by hand.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
COLORS = {"cpu": "#6b7280", "omp": "#2a7de1", "cuda": "#76b900"}
CUDA_DEFAULT = "160x128"
OMP_DEFAULT = "24 threads dynamic:16"


def label(impl, variant):
    return {"cpu": "CPU, 1 thread", "omp": "OpenMP, 24 threads", "cuda": f"CUDA {variant}"}[impl]


def style(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def best_per_k(df):
    """The default config of each implementation, one row per (impl, variant, k)."""
    cpu = df[df.implementation == "cpu"]
    omp = df[(df.implementation == "omp") & (df.config == OMP_DEFAULT)]
    cuda = df[(df.implementation == "cuda") & df.config.isin([CUDA_DEFAULT, "own chunk4096", "cublas chunk4096"])]
    return pd.concat([cpu, omp, cuda])


def plot_time_vs_k(df, out):
    d = best_per_k(df)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (impl, var), g in d.groupby(["implementation", "variant"]):
        g = g.sort_values("k")
        ax.plot(g.k, g.total_ms, "o-", color=COLORS[impl], label=label(impl, var))
    ax.set_yscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel("total time (ms, log)")
    ax.set_title("Classification time vs k (20k x 20k)")
    ax.set_xticks(sorted(d.k.unique()))
    ax.legend()
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def plot_speedup(df, out):
    d = best_per_k(df)
    base = d[d.implementation == "cpu"].set_index("k").total_ms
    groups = [(i, v) for (i, v), _ in d.groupby(["implementation", "variant"]) if i != "cpu"]
    ks = sorted(base.index)
    x = np.arange(len(ks))
    w = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for n, (impl, var) in enumerate(groups):
        g = d[(d.implementation == impl) & (d.variant == var)].set_index("k").total_ms
        sp = [base[k] / g[k] for k in ks]
        bars = ax.bar(x + (n - (len(groups) - 1) / 2) * w, sp, w, color=COLORS[impl], label=label(impl, var))
        ax.bar_label(bars, fmt="%.0fx", fontsize=8, padding=2)
    ax.set_xticks(x, [str(k) for k in ks])
    ax.set_xlabel("k")
    ax.set_ylabel("speedup vs 1-thread CPU")
    ax.set_title("Speedup over the single-thread reference")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend(loc="upper center", ncol=len(groups), frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def plot_thread_scaling(df, out):
    o = df[(df.implementation == "omp") & (df.k == 3) & df.config.str.endswith("dynamic:16")].copy()
    o["threads"] = o.config.str.split().str[0].astype(int)
    o = o.sort_values("threads")
    t1 = o.loc[o.threads == 1, "total_ms"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(o.threads, t1 / o.total_ms, "o-", color=COLORS["omp"], label="measured")
    ax.plot(o.threads, o.threads, "--", color="#999", label="ideal")
    ax.axvline(8, color="#d97706", alpha=0.5, lw=1)
    ax.text(8.2, 1, "8 P-cores", color="#d97706", fontsize=8)
    ax.set_xlabel("threads")
    ax.set_ylabel("speedup vs 1 thread (OpenMP)")
    ax.set_title("OpenMP thread scaling (k=3, 20k x 20k)")
    ax.legend()
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def plot_gpu_variants(df, out):
    d = df[(df.implementation == "cuda") & df.config.isin([CUDA_DEFAULT, "own chunk4096", "cublas chunk4096"])]
    names = {"v0": "v0 naive", "v1": "v1 shared-memory tiles", "v2-own": "v2 own SGEMM + top-k",
             "v2-cublas": "v2 cuBLAS + top-k"}
    colors = {"v0": "#b7d98a", "v1": "#8fc43f", "v2-own": "#4d8f00", "v2-cublas": "#2f5d00"}
    ks = sorted(d.k.unique())
    x = np.arange(len(ks))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7, 4))
    for n, (var, nm) in enumerate(names.items()):
        g = d[d.variant == var].set_index("k").total_ms
        bars = ax.bar(x + (n - (len(names) - 1) / 2) * w, [g[k] for k in ks], w, color=colors[var], label=nm)
        ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=2)
    ax.set_yscale("log")
    ax.set_xticks(x, [str(k) for k in ks])
    ax.set_xlabel("k")
    ax.set_ylabel("total time (ms, log)")
    ax.set_title("CUDA variants, total time (20k x 20k)")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    table = d.pivot(index="variant", columns="k", values="total_ms").loc[list(names)]
    print("total ms per variant and k (from the CSV):")
    print(table.round(2).to_string())


def plot_launch_heatmap(df, out):
    c = df[(df.implementation == "cuda") & (df.k == 3) & (df.variant == "v0")].copy()
    c["blocks"] = c.config.str.split("x").str[0].astype(int)
    c["threads"] = c.config.str.split("x").str[1].astype(int)
    p = c.pivot(index="blocks", columns="threads", values="total_ms").sort_index()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(p.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(p.columns)), p.columns)
    ax.set_yticks(range(len(p.index)), p.index)
    thr = p.values.min() + 0.5 * (p.values.max() - p.values.min())
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > thr else "black")
    ax.set_xlabel("threads per block")
    ax.set_ylabel("blocks")
    ax.set_title("CUDA v0 total time (ms), k=3")
    fig.colorbar(im, label="ms (lower is better)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


FULL_CHUNK_CFG = "cublas chunk2048"
FULL_IMPLS = [("cpu", "ref", "CPU, 1 thread", "#6b7280"), ("omp", "ref", "OpenMP, 24 threads", "#2a7de1"),
              ("cuda", "v0", "CUDA v0", "#b7d98a"), ("cuda", "v1", "CUDA v1", "#8fc43f"),
              ("cuda", "v2-own", "CUDA v2 own SGEMM", "#4d8f00"), ("cuda", "v2-cublas", "CUDA v2 cuBLAS", "#2f5d00")]


def plot_full_accuracy(full, small, out):
    a = full[(full.variant == "v2-cublas") & (full.config == FULL_CHUNK_CFG)].sort_values("k")
    n_ref, n_q = int(a.n_ref.iloc[0]), int(a.n_query.iloc[0])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(a.k, a.accuracy * 100, "o-", color=COLORS["cuda"], label=f"{n_ref:,} reference plots")
    s = small[small.implementation == "cpu"].sort_values("k")
    ax.plot(s.k, s.accuracy * 100, "s--", color=COLORS["cpu"], label=f"{int(s.n_ref.iloc[0]):,} reference plots")
    best = a.loc[a.accuracy.idxmax()]
    ax.annotate(f"best k={int(best.k)}: {best.accuracy * 100:.2f}%", (best.k, best.accuracy * 100),
                textcoords="offset points", xytext=(40, -30), fontsize=8, arrowprops={"arrowstyle": "-", "color": "#999"})
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 5, 10, 20, 50, 100, 150], ["1", "3", "5", "10", "20", "50", "100", "150"])
    ax.set_xlabel("k (log)")
    ax.set_ylabel("accuracy on the query set (%)")
    ax.set_title(f"Accuracy vs k ({n_q:,} queries)")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def plot_full_time(full, out):
    k = 3
    rows = []
    for impl, var, name, color in FULL_IMPLS:
        g = full[(full.implementation == impl) & (full.variant == var) & (full.k == k)]
        if impl == "cuda" and var != "v0" and var != "v1":
            g = g[g.config == f"{var.split('-')[1]} chunk2048"]
        if len(g):
            rows.append((name, color, g.total_ms.iloc[0] / 1e3))
    cpu_s = next(t for n, _, t in rows if n.startswith("CPU"))
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh([n for n, _, _ in rows], [t for _, _, t in rows], color=[c for _, c, _ in rows])
    ax.bar_label(bars, labels=[f"{t:.1f} s" if t == cpu_s else f"{t:.2f} s ({cpu_s / t:.0f}x)"
                               for _, _, t in rows], fontsize=8, padding=3)
    ax.set_xscale("log")
    ax.set_xlim(right=max(t for _, _, t in rows) * 12)
    ax.invert_yaxis()
    ax.set_xlabel("total time (s, log); in brackets: speedup over 1-thread CPU")
    n_ref, n_q = int(full.n_ref.iloc[0]), int(full.n_query.iloc[0])
    ax.set_title(f"Full dataset, k={k} ({n_ref:,} x {n_q:,})")
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/sweep.csv")
    ap.add_argument("--full-results", default="results/full.csv")
    ap.add_argument("--out", default="docs/img")
    a = ap.parse_args()
    df = pd.read_csv(ROOT / a.results)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    plot_time_vs_k(df, out / "time_vs_k.png")
    plot_speedup(df, out / "speedup.png")
    plot_thread_scaling(df, out / "thread_scaling.png")
    plot_launch_heatmap(df, out / "launch_heatmap.png")
    plot_gpu_variants(df, out / "gpu_variants.png")
    if (ROOT / a.full_results).exists():
        full = pd.read_csv(ROOT / a.full_results)
        plot_full_accuracy(full, df, out / "full_accuracy_vs_k.png")
        plot_full_time(full, out / "full_time.png")
    print("wrote", ", ".join(sorted(p.name for p in out.glob("*.png"))))


if __name__ == "__main__":
    main()
