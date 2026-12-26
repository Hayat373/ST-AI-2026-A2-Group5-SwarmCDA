"""Figures 3 and 4 of the IEEE Access manuscript, drawn at their printed size so the text is 7-8 pt.

Reads the matched-budget CIFAR-100-C runs (results/ctta/cifar100c/matched), the same logs as
experiments/analyze_ctta.py, and writes to report/ieee_access/figures/:
  fig_swarm_weights.pdf    one column (3.5 in): global-best loss weights along the stream (Fig. 3)
  fig_search_vs_fixed.pdf  full width (7.16 in): fitness of the committed weighting and cumulative online error
                           of PSO, equal-budget random search and the fixed weighting (Fig. 4)

    python experiments/paper_figures.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analyze_ctta import FIXED, OURS, RANDOM, ROOT, load

import matplotlib.pyplot as plt  # noqa: E402  (backend set by analyze_ctta)
from matplotlib.ticker import MaxNLocator  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.titlesize": 8})


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def swarm_weights(runs, out: Path) -> None:
    rs = list(runs[OURS].values())
    traces = [np.asarray(r.get("gbest_trace_every10", [])) for r in rs]
    traces = [t for t in traces if t.ndim == 2 and len(t)]
    L = min(len(t) for t in traces)
    T = np.stack([t[:L] for t in traces])  # orders x points x 3
    x = np.arange(L) * 10 + 1
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for b in rs[0].get("domain_start_batches", [])[1:]:
        ax.axvline(b, color="0.85", lw=0.6, zorder=0)
    for k, lab in enumerate([r"$\lambda_H$ (entropy)", r"$\lambda_M$ (diversity)", r"$\lambda_A$ (anchor)"]):
        mu, sd = T[:, :, k].mean(0), T[:, :, k].std(0)
        ax.plot(x, mu, lw=1.6, label=lab)
        ax.fill_between(x, mu - sd, mu + sd, alpha=0.15)
    shifts = [b for r in rs for b in r.get("shift_batches", [])]
    if shifts:
        ax.plot(shifts, np.full(len(shifts), 2.18), "v", color="crimson", ms=3.5, label="detected shift")
    ax.set_ylim(-0.1, 2.3)
    ax.set_xlabel("Batch index")
    ax.set_ylabel(r"Global-best weight $g^*$")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, columnspacing=1.0)
    save(fig, out, "fig_swarm_weights")


def search_vs_fixed(runs, out: Path) -> None:
    labels = {OURS: "PSO (SwarmCDA)", RANDOM: "Random search (same $E$)", FIXED: "Fixed weighting (no search)"}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 1.9))
    for m in (OURS, RANDOM):
        fits = [np.asarray(r["fit_trace"])[:, 0] for r in runs[m].values() if r.get("fit_trace")]
        if not fits:
            continue
        L = min(len(f) for f in fits)
        F = np.stack([f[:L] for f in fits])
        xb = np.arange(1, L + 1)
        mu, sd = F.mean(0), F.std(0)
        axes[0].plot(xb, mu, lw=1.5 if m == OURS else 1.0, label=f"{labels[m]}, {len(fits)} runs")
        axes[0].fill_between(xb, mu - sd, mu + sd, alpha=0.12)
    for m in (OURS, RANDOM, FIXED):
        E = np.array([r["per_domain_err"] for r in runs[m].values()])
        cum = np.cumsum(E, axis=1) / np.arange(1, E.shape[1] + 1)
        x = np.arange(1, E.shape[1] + 1)
        mu, sd = cum.mean(0), cum.std(0, ddof=1)
        axes[1].plot(x, mu, marker="o", ms=2.5, lw=1.5 if m == OURS else 1.0, label=labels[m])
        axes[1].fill_between(x, mu - sd, mu + sd, alpha=0.10)
    axes[0].set_xlabel("Batch index")
    axes[0].set_ylabel(r"Fitness $F(g^*)$")
    axes[0].set_title("(a) Label-free fitness of the committed weighting")
    axes[0].legend(loc="lower right")
    axes[1].set_xlabel("Target domain index in the stream")
    axes[1].set_ylabel("Cumulative online error (%)")
    axes[1].set_title("(b) Cumulative online error")
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].legend(loc="upper right")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig_search_vs_fixed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=str(ROOT / "results" / "ctta" / "cifar100c" / "matched"))
    ap.add_argument("--fig-dir", default=str(ROOT / "report" / "ieee_access" / "figures"))
    a = ap.parse_args()
    runs = load(Path(a.run_dir))
    out = Path(a.fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    swarm_weights(runs, out)
    search_vs_fixed(runs, out)
    print(f"wrote fig_swarm_weights and fig_search_vs_fixed to {out}")


if __name__ == "__main__":
    main()
