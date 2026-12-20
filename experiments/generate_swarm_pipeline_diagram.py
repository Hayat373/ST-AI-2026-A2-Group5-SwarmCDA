"""Vector diagram (PDF + SVG) of SwarmCDA's sequential target-batch swarm update and
domain-shift re-diversification (Section 3 of the paper).

Panel (a): per-batch pipeline.  Panel (b): velocity-vector composition of one particle in the
(lambda_H, lambda_M) plane.  Panel (c): swarm before / after re-diversification.

Panel (a) reads left to right; particle positions are lambda_i, look-ahead parameters theta_a.

Writes report/figures/fig3_swarm_pipeline.{pdf,svg,png}.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"

C_DATA, C_MODEL, C_SWARM, C_SHIFT, C_OUT = "#dbe9f6", "#e3f1df", "#fdebd3", "#f8d7da", "#ece6f5"


def box(ax, xy, w, h, text, color, fs=7.2):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=color, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)
    return (x, y, w, h)


def arrow(ax, p, q, text="", style="-|>", ls="-", color="#333333", fs=6.5, rad=0.0, off=(0, 0.012)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=0.9, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, fontsize=fs, ha="center", color=color)


def panel_pipeline(ax):
    """Left-to-right flow: top row (predict, detect, re-diversify), bottom row (gradients, swarm step,
    bests and move, commit); the dashed arrow loops back to the next batch."""
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) Sequential target-batch update (one batch $x_b$)", fontsize=9, loc="left")
    bw, bh = 0.158, 0.21
    xs = [0.012, 0.214, 0.416, 0.618, 0.82]
    y1, y2 = 0.70, 0.36
    b1 = box(ax, (xs[0], y1), bw, bh, "Unlabeled batch\n$x_b\\sim\\mathcal{D}_t$\n(domain unknown)", C_DATA)
    b2 = box(ax, (xs[1], y1), bw, bh, "Predict $\\hat y_b$ with\n$f_{\\theta_a}(x_b)$\n(1 fwd)", C_MODEL)
    b3 = box(ax, (xs[2], y1), bw, bh, "Shift detector\n$h_b=\\bar{\\mathcal{H}}/\\ln K$\nflag if $|h_b-\\mu|>\\kappa\\sigma$", C_SHIFT)
    b4 = box(ax, (xs[3], y1), bw, bh, "Re-diversify\nkeep $g^*$, resample\n$\\lambda_i\\sim U(\\Omega)$, reset $v_i,p_i$", C_SHIFT)
    b5 = box(ax, (xs[1], y2), bw, bh, "Term gradients (2 bwd)\n$g_H=\\nabla_{\\theta_a}\\mathcal{H}$, $g_M=\\nabla_{\\theta_a}\\mathcal{H}_M$\n$g_A=2(\\theta_a-\\theta_a^0)$", C_MODEL)
    b6 = box(ax, (xs[2], y2), bw, bh, "Swarm step ($E$ fwd)\n$g^*$ and $E{-}1$ particles:\n$\\theta_a'=\\mathrm{Adam}(\\theta_a,g(\\lambda_i))$\n$F_i=F(f_{\\theta_a'}(x_b))$", C_SWARM, fs=6.9)
    b7 = box(ax, (xs[3], y2), bw, bh, "Update $p_i$, $g^*\\!=\\arg\\max F$\n$v_i\\leftarrow wv_i+c_1r_1(p_i-\\lambda_i)$\n$+\\,c_2r_2(g^*-\\lambda_i)$\n$\\lambda_i\\leftarrow\\mathrm{clip}_\\Omega(\\lambda_i+v_i)$", C_SWARM, fs=6.9)
    b8 = box(ax, (xs[4], y2), bw, bh, "Commit\n$\\theta_a\\leftarrow\\mathrm{Adam}(\\theta_a,g(g^*))$", C_OUT)

    def r(b):
        return (b[0] + b[2], b[1] + b[3] / 2)

    def l(b):
        return (b[0], b[1] + b[3] / 2)

    def btm(b, dx=0.0):
        return (b[0] + b[2] / 2 + dx, b[1])

    def top(b, dx=0.0):
        return (b[0] + b[2] / 2 + dx, b[1] + b[3])

    arrow(ax, r(b1), l(b2))
    arrow(ax, r(b2), l(b3))
    arrow(ax, r(b3), l(b4), "shift", color="#b02a37", off=(0, 0.035), fs=6.2)
    arrow(ax, btm(b2), top(b5), "$\\mathcal{H},\\mathcal{H}_M$", off=(0.04, 0))
    arrow(ax, btm(b3), top(b6), "no shift", off=(0.04, 0))
    arrow(ax, btm(b4), (b6[0] + b6[2] - 0.01, b6[1] + b6[3]), "", color="#b02a37")
    arrow(ax, r(b5), l(b6))
    arrow(ax, r(b6), l(b7))
    arrow(ax, r(b7), l(b8))
    # loop back: Commit -> next batch
    yl = 0.22
    ax.plot([btm(b8)[0], btm(b8)[0]], [b8[1], yl], ls="--", lw=0.9, color="#333333")
    ax.plot([btm(b8)[0], btm(b1)[0]], [yl, yl], ls="--", lw=0.9, color="#333333")
    arrow(ax, (btm(b1)[0], yl), btm(b1), ls="--")
    ax.text(xs[0], yl - 0.07, "next batch $x_{b+1}$: loop over $b=1,2,\\dots$ (no labels, no domain boundaries)",
            fontsize=6.8, ha="left")
    ax.text(1.0, yl - 0.03, "$g(\\lambda)=\\lambda_H g_H-\\lambda_M g_M+\\lambda_A g_A$\n"
                                "$F=(\\mathcal{H}_M-\\mathcal{H})/\\ln K$\n"
                                "cost/batch: $(1+E)$ fwd + 2 bwd",
            fontsize=6.6, ha="right", va="top", bbox=dict(fc="white", ec="#999999", lw=0.6))


def vec(ax, p, d, color, label, lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch(p, (p[0] + d[0], p[1] + d[1]), arrowstyle="-|>", mutation_scale=10,
                                 lw=lw, color=color, linestyle=ls, shrinkA=0, shrinkB=0))
    ax.plot([], [], color=color, lw=lw, ls=ls, label=label)


def panel_vectors(ax):
    x = np.array([0.55, 0.70])
    v = np.array([0.18, -0.10])
    p = np.array([0.95, 1.05])
    g = np.array([1.35, 0.75])
    w, c1r1, c2r2 = 0.72, 0.6, 0.7
    a, b_, c = w * v, c1r1 * (p - x), c2r2 * (g - x)
    vn = a + b_ + c
    vec(ax, x, a, "#6c757d", "inertia $w\\,v_i$")
    vec(ax, x + a, b_, "#1f77b4", "cognitive $c_1r_1(p_i-\\lambda_i)$")
    vec(ax, x + a + b_, c, "#d62728", "social $c_2r_2(g^*-\\lambda_i)$")
    vec(ax, x, vn, "#2ca02c", "new velocity $v_i'$", lw=2.2)
    ax.scatter(*x, s=30, c="k", zorder=5)
    ax.scatter(*p, s=40, marker="s", c="#1f77b4", zorder=5)
    ax.scatter(*g, s=90, marker="*", c="#d62728", zorder=5)
    ax.scatter(*(x + vn), s=30, facecolors="white", edgecolors="k", zorder=5)
    ax.annotate("$\\lambda_i$", x, (x[0] - 0.12, x[1] - 0.06), fontsize=8)
    ax.annotate("$p_i$", p, (p[0] - 0.02, p[1] + 0.05), fontsize=8)
    ax.annotate("$g^*$", g, (g[0] + 0.03, g[1] + 0.03), fontsize=8)
    ax.annotate("$\\lambda_i'=\\lambda_i+v_i'$", x + vn, (x[0] + vn[0] - 0.02, x[1] + vn[1] + 0.06), fontsize=7)
    ax.set_xlim(0.3, 1.8)
    ax.set_ylim(0.3, 1.4)
    ax.set_xlabel("$\\lambda_H$ (entropy weight)", fontsize=8)
    ax.set_ylabel("$\\lambda_M$ (diversity weight)", fontsize=8)
    ax.set_title("(b) Particle velocity update (vector form)", fontsize=9, loc="left")
    ax.legend(fontsize=6.3, loc="lower right")
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)


def panel_rediv(ax):
    rng = np.random.default_rng(3)
    g = np.array([1.35, 0.75])
    old = g + rng.normal(0, 0.06, size=(7, 2))
    new = rng.uniform([0, 0], [2, 2], size=(7, 2))
    ax.add_patch(plt.Rectangle((0, 0), 2, 2, fill=False, ls=":", lw=0.8, ec="#555555"))
    ax.scatter(old[:, 0], old[:, 1], s=25, facecolors="none", edgecolors="#6c757d", label="swarm before shift (collapsed)")
    ax.scatter(new[:, 0], new[:, 1], s=25, c="#ff7f0e", label="re-sampled $\\lambda_i\\sim U(\\Omega)$")
    for o, n in zip(old, new):
        ax.add_patch(FancyArrowPatch(o, n, arrowstyle="-|>", mutation_scale=7, lw=0.6, color="#ff7f0e", ls="--", alpha=0.7))
    ax.scatter(*g, s=110, marker="*", c="#d62728", zorder=5, label="$g^*$ kept (warm start)")
    ax.set_xlim(-0.1, 2.1)
    ax.set_ylim(-0.1, 2.75)
    ax.set_xlabel("$\\lambda_H$", fontsize=8)
    ax.set_ylabel("$\\lambda_M$", fontsize=8)
    ax.set_title("(c) Re-diversification at a detected shift", fontsize=9, loc="left")
    ax.legend(fontsize=6.3, loc="upper center", ncol=2)
    ax.text(1.98, 0.03, "$\\Omega$ = search bounds", fontsize=6.5, ha="right")
    ax.tick_params(labelsize=7)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "svg.fonttype": "none"})
    fig = plt.figure(figsize=(10, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0], hspace=0.22, wspace=0.25)
    panel_pipeline(fig.add_subplot(gs[0, :]))
    panel_vectors(fig.add_subplot(gs[1, 0]))
    panel_rediv(fig.add_subplot(gs[1, 1]))
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"fig3_swarm_pipeline.{ext}", bbox_inches="tight", dpi=220 if ext == "png" else None)
    print(f"Saved {OUT / 'fig3_swarm_pipeline'}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
