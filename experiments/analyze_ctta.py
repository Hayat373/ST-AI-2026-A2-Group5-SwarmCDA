"""Statistics, Wilcoxon Win/Tie/Loss tables and LaTeX export for the CTTA benchmark.

Reads results/ctta/<benchmark>/<budget>/*.json (one file per method x domain order) and writes
to results/ctta/<benchmark>/<budget>/analysis/ and report/tables/ctta_<benchmark>_<budget>_*.tex:

  main.csv / main.tex          mean +- std over the runs (domain orders): online error, best run, gap to the
                               best method, BWT, source forgetting, per-batch latency, measured compute;
                               Holm-adjusted Wilcoxon p vs SwarmCDA and the +/=/- verdict
  wtl.csv / wtl.tex            per-run Win/Tie/Loss counts, mean paired difference with a 95% bootstrap CI,
                               raw and Holm-adjusted Wilcoxon p, verdict, for online error and BWT
  ablation.csv / ablation.tex  ablation variants (and diagnostics) vs full SwarmCDA, with 95% CI and Wilcoxon p
  detector.csv                 precision / recall of the label-free shift detector against the true boundaries
  per_domain.csv               online error per corruption/domain on the canonical order
  fig_per_domain, fig_err_box, fig_trajectory, fig_swarm_convergence, fig_search_convergence (.pdf/.svg/.png)

With several --benchmarks it also writes to report/tables/:
  ctta_summary_<budget>.tex    one +/=/- cell per (baseline, benchmark) and the total +/=/- count
  ctta_detector_<budget>.tex   detector precision / recall per benchmark
  ctta_latency_clean.tex       latency of one process alone on one GPU (results/ctta_latency/<bench>/), if present
  ctta_tuning.tex              design study on the held-out validation corruptions (results/ctta/<bench>_val/), if present
  ctta_onestep*.tex            Tent / SHOT-IM / EATA with one gradient step per batch on CIFAR-100-C and Office-Home
                               (results/ctta/<bench>/default/) vs their matched 3-step runs and SwarmCDA, if present
  ctta_numbers_<budget>.tex    every number quoted in the paper text as a LaTeX macro (\\res{bench}{method}{field}),
                               so the text follows the tables automatically when more runs are added

Verdict convention (from the SwarmCDA side): '+' SwarmCDA significantly better (Holm-adjusted p < alpha
over the six baselines), '-' significantly worse, '=' no significant difference.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OURS = "SwarmCDA (Ours)"
BASELINES = ["Source-Only", "BN-Adapt", "Tent", "SHOT-IM", "EATA", "CoTTA"]
ABL_PREFIX = "Abl: "
DIAG_PREFIX = "Diag: "
RANDOM = "Abl: Random search (same E)"
FIXED = "Abl: Fixed weights (no PSO)"
NAMES = {"cifar10c": "CIFAR-10-C", "cifar100c": "CIFAR-100-C", "office_home": "Office-Home", "synthetic": "Synthetic"}
# metric -> (lower is better?)
METRICS = {"online_err": True, "bwt": False, "src_forgetting": True, "latency_ms_mean": True}
PM = r"$\pm$"
# short keys of the macros in report/tables/ctta_numbers_<budget>.tex
SHORT = {"Source-Only": "source", "BN-Adapt": "bn", "Tent": "tent", "SHOT-IM": "shot", "EATA": "eata", "CoTTA": "cotta",
         OURS: "swarm", FIXED: "fixed", RANDOM: "random", "Abl: Entropy-only fitness": "entonly",
         "Abl: Static PSO (no re-div)": "static", "Abl: Entropy-only + Static": "entstatic",
         "Diag: Oracle re-div (true boundaries)": "oracle"}
NUMS: Dict[str, str] = {}


def short(m: str) -> str:
    return SHORT.get(m) or re.sub(r"[^a-z0-9]", "", m.lower())


def tnum(x, nd: int = 2, sign: bool = False) -> str:
    """Number for running text: a real minus sign, optional explicit plus."""
    if x is None or not np.isfinite(x):
        return "--"
    t = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return "\\ensuremath{-}" + t[1:] if t.startswith("-") else t


def sd(v) -> float:
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if len(v) > 1 else 0.0


def load(run_dir: Path) -> Dict[str, Dict[int, dict]]:
    out: Dict[str, Dict[int, dict]] = {}
    for f in sorted(run_dir.glob("*__perm*.json")):
        r = json.loads(f.read_text())
        out.setdefault(r["method"], {})[int(r["perm_id"])] = r
    return out


def paired(runs, a: str, b: str, key: str) -> Tuple[np.ndarray, np.ndarray]:
    ids = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    return (np.array([runs[a][i][key] for i in ids], float), np.array([runs[b][i][key] for i in ids], float))


def wilcoxon_p(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.allclose(x - y, 0.0):
        return 1.0
    return float(stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)


def wtl(ours: np.ndarray, base: np.ndarray, lower_better: bool, tie_tol: float) -> Tuple[int, int, int]:
    d = (base - ours) if lower_better else (ours - base)  # > 0 means SwarmCDA better
    return int((d > tie_tol).sum()), int((np.abs(d) <= tie_tol).sum()), int((d < -tie_tol).sum())


def verdict(ours: np.ndarray, base: np.ndarray, lower_better: bool, alpha: float) -> Tuple[str, float]:
    p = wilcoxon_p(ours, base)
    if p >= alpha:
        return "=", p
    better = np.median(ours - base) < 0 if lower_better else np.median(ours - base) > 0
    return ("+" if better else "-"), p


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for k, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - k) * p))
        out[name] = running
    return out


def boot_ci(d: np.ndarray, n_boot: int = 10000, seed: int = 0) -> Tuple[float, float, float]:
    """Mean of the paired differences and its 95% percentile bootstrap confidence interval."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(d) == 1:
        return float(d[0]), float(d[0]), float(d[0])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt_ci(d: np.ndarray) -> str:
    mu, lo, hi = boot_ci(d)
    return "--" if not np.isfinite(mu) else f"{mu:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def verdict_from(p: float, d_median: float, lower_better: bool, alpha: float) -> str:
    if not np.isfinite(p) or p >= alpha:
        return "="
    return "+" if ((d_median < 0) if lower_better else (d_median > 0)) else "-"


def ms(v) -> str:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return "--"
    return f"{v.mean():.2f} {PM} {v.std(ddof=1) if len(v) > 1 else 0.0:.2f}"


def fmt_p(p: float) -> str:
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


FIG_NAMES = ("fig_per_domain", "fig_err_box", "fig_trajectory", "fig_swarm_convergence", "fig_search_convergence")


def save_fig(fig, out: Path, name: str) -> None:
    """Vector PDF (for LaTeX), SVG (vector graphics required by the course) and PNG preview."""
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.svg")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def trajectory_figure(runs, meths, disp: str, n: int, out: Path) -> None:
    """Online-error trajectory along the stream (mean +/- std over domain orders)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for m in meths:
        E = np.array([r["per_domain_err"] for r in runs[m].values()])
        if E.ndim != 2 or E.shape[0] == 0:
            continue
        cum = np.cumsum(E, axis=1) / np.arange(1, E.shape[1] + 1)
        x = np.arange(1, E.shape[1] + 1)
        lw = 2.4 if m == OURS else 1.2
        for ax, Y in ((axes[0], E), (axes[1], cum)):
            mu, sd = Y.mean(0), Y.std(0, ddof=1) if Y.shape[0] > 1 else np.zeros(Y.shape[1])
            ax.plot(x, mu, lw=lw, marker="o", ms=2.5, label=m)
            ax.fill_between(x, mu - sd, mu + sd, alpha=0.12)
    axes[0].set_title("Online error at each stream position")
    axes[1].set_title("Cumulative mean online error")
    for ax in axes:
        ax.set_xlabel("Target domain index in the stream")
        ax.set_ylabel("Online error (%)")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle(f"{disp}: error trajectory over {n} random domain orders (band = $\\pm$1 std)", fontsize=10)
    fig.tight_layout()
    save_fig(fig, out, "fig_trajectory")


def swarm_figure(runs, disp: str, out: Path) -> None:
    """Convergence of the swarm: global-best weights (and fitness, if logged) along the stream."""
    rs = list(runs.get(OURS, {}).values())
    traces = [np.asarray(r.get("gbest_trace_every10", [])) for r in rs]
    traces = [t for t in traces if t.ndim == 2 and len(t)]
    if not traces:
        return
    L = min(len(t) for t in traces)
    T = np.stack([t[:L] for t in traces])  # orders x points x 3
    x = np.arange(L) * 10 + 1
    fits = [np.asarray(r["fit_trace"]) for r in rs if r.get("fit_trace")]
    ncol = 2 if fits else 1
    fig, axes = plt.subplots(1, ncol, figsize=(5.4 * ncol if fits else 7.0, 3.6), squeeze=False)
    ax = axes[0, 0]
    for k, lab in enumerate([r"$\lambda_H$ (entropy)", r"$\lambda_M$ (diversity)", r"$\lambda_A$ (anchor)"]):
        mu, sd = T[:, :, k].mean(0), T[:, :, k].std(0)
        ax.plot(x, mu, lw=1.8, label=lab)
        ax.fill_between(x, mu - sd, mu + sd, alpha=0.15)
    starts = rs[0].get("domain_start_batches", [])[1:]
    for b in starts:
        ax.axvline(b, color="0.85", lw=0.6, zorder=0)
    shifts = [b for r in rs for b in r.get("shift_batches", [])]
    if shifts:
        ax.plot(shifts, np.full(len(shifts), ax.get_ylim()[1] * 0.97), "v", color="crimson", ms=4,
                label="detected shift (all orders)")
    ax.set_xlabel("Batch index")
    ax.set_ylabel("Global-best weight $g^*$")
    ax.set_title("Global-best loss weights (grey: true domain boundaries)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    if fits:
        L2 = min(len(f) for f in fits)
        F = np.stack([f[:L2] for f in fits])  # orders x batches x 2 (g* fitness, swarm mean fitness)
        xb = np.arange(1, L2 + 1)
        ax2 = axes[0, 1]
        for k, lab in enumerate(["global best $F(g^*)$", "mean of evaluated particles"]):
            mu, sd = F[:, :, k].mean(0), F[:, :, k].std(0)
            ax2.plot(xb, mu, lw=1.4, label=lab)
            ax2.fill_between(xb, mu - sd, mu + sd, alpha=0.15)
        for b in starts:
            ax2.axvline(b, color="0.85", lw=0.6, zorder=0)
        ax2.set_xlabel("Batch index")
        ax2.set_ylabel("Label-free fitness $F$")
        ax2.set_title("Fitness convergence of the swarm")
        ax2.legend(fontsize=7)
        ax2.grid(alpha=0.3)
    fig.suptitle(f"{disp}: SwarmCDA swarm convergence (mean $\\pm$1 std over {len(T)} orders)", fontsize=10)
    fig.tight_layout()
    save_fig(fig, out, "fig_swarm_convergence")


def search_figure(runs, disp: str, out: Path) -> bool:
    """PSO vs equal-budget random search vs fixed weights: (a) label-free fitness of the committed
    weighting F(g*) per batch, (b) cumulative online error. The course's 'convergence' figure for this problem."""
    have = [m for m in (OURS, RANDOM) if m in runs]
    if RANDOM not in runs:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    labels = {OURS: "PSO (SwarmCDA)", RANDOM: "Random search (same E)", FIXED: "Fixed weights (no search)"}
    for m in have:
        fits = [np.asarray(r["fit_trace"])[:, 0] for r in runs[m].values() if r.get("fit_trace")]
        if fits:
            L = min(len(f) for f in fits)
            F = np.stack([f[:L] for f in fits])
            xb = np.arange(1, L + 1)
            mu, sd = F.mean(0), F.std(0)
            axes[0].plot(xb, mu, lw=1.6 if m == OURS else 1.1, label=f"{labels[m]} ({len(fits)} runs)")
            axes[0].fill_between(xb, mu - sd, mu + sd, alpha=0.12)
    for m in [x for x in (OURS, RANDOM, FIXED) if x in runs]:
        E = np.array([r["per_domain_err"] for r in runs[m].values()])
        cum = np.cumsum(E, axis=1) / np.arange(1, E.shape[1] + 1)
        x = np.arange(1, E.shape[1] + 1)
        mu, sd = cum.mean(0), cum.std(0, ddof=1) if cum.shape[0] > 1 else np.zeros(cum.shape[1])
        axes[1].plot(x, mu, marker="o", ms=2.5, lw=1.8 if m == OURS else 1.1, label=labels[m])
        axes[1].fill_between(x, mu - sd, mu + sd, alpha=0.12)
    axes[0].set_xlabel("Batch index")
    axes[0].set_ylabel("Fitness $F(g^*)$ of the committed weighting")
    axes[0].set_title("(a) Label-free fitness per batch")
    axes[1].set_xlabel("Target domain index in the stream")
    axes[1].set_ylabel("Cumulative mean online error (%)")
    axes[1].set_title("(b) Cumulative online error")
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"{disp}: PSO vs equal-budget random search vs fixed weights (mean $\\pm$1 std)", fontsize=10)
    fig.tight_layout()
    save_fig(fig, out, "fig_search_convergence")
    return True


def detector_stats(runs, window: int = 3) -> Dict[str, float]:
    """A flag is correct if it falls within `window` batches after the first batch of a new domain."""
    rs = list(runs.get(OURS, {}).values())
    n_flags = n_correct = n_bound = n_found = 0
    for r in rs:
        starts = r.get("domain_start_batches", [])[1:]
        flags = r.get("shift_batches", []) or []
        n_flags += len(flags)
        n_bound += len(starts)
        n_correct += sum(any(s <= f <= s + window for s in starts) for f in flags)
        n_found += sum(any(s <= f <= s + window for f in flags) for s in starts)
    n = max(1, len(rs))
    return {"runs": len(rs), "flags/run": n_flags / n, "boundaries/run": n_bound / n,
            "precision": (n_correct / n_flags) if n_flags else float("nan"),
            "recall": (n_found / n_bound) if n_bound else float("nan")}


def tex_table(df: pd.DataFrame, caption: str, label: str, colspec: str) -> str:
    """LaTeX table; needs \\usepackage{booktabs,adjustbox}. Wide tables shrink to the text width."""
    def esc(s: str) -> str:  # escape "_" outside math only ($...$ segments are kept as they are)
        parts = s.split("$")
        return "$".join(x if k % 2 else x.replace("_", r"\_") for k, x in enumerate(parts))
    head = " & ".join(str(c).replace("%", r"\%") for c in df.columns) + r" \\"
    rows = "\n".join(" & ".join(str(c) for c in r) + r" \\" for r in df.itertuples(index=False))
    label = label.replace("_", "-")  # no escaped characters inside \label
    return (
        "\\begin{table}[t]\n\\centering\n\\scriptsize\n"
        f"\\caption{{{esc(caption)}}}\n\\label{{{label}}}\n"
        "\\begin{adjustbox}{max width=\\linewidth}\n"
        + esc(f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{head}\n\\midrule\n{rows}\n\\bottomrule\n\\end{{tabular}}\n")
        + "\\end{adjustbox}\n\\end{table}\n"
    )


def analyze(bench: str, budget: str, alpha: float, tie_tol: float, export: bool) -> Dict[str, Tuple[str, float]]:
    run_dir = ROOT / "results" / "ctta" / bench / budget
    runs = load(run_dir)
    if OURS not in runs:
        raise SystemExit(f"No '{OURS}' runs in {run_dir}")
    out = run_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    n = len(runs[OURS])
    if n < 6:
        print(f"WARNING: {bench}: only {n} orders - a two-sided Wilcoxon test cannot reach p<0.05 with n<6.")
    disp = NAMES.get(bench, bench)
    # runs made before the revision fixes (EATA margin 0.05, CoTTA with 4 augmentations) do not log these keys
    legacy = sorted({m for m, key in (("EATA", "eata_d_margin"), ("CoTTA", "cotta_n_aug")) if m in runs
                     for r in runs[m].values() if key not in r})
    if legacy:
        print(f"WARNING: {bench}: {', '.join(legacy)} runs from before the revision fixes are still in {run_dir} "
              f"(re-run them with the current code); the paper numbers stay marked as interim.")

    # ---- main table -----------------------------------------------------------------
    main_rows, wtl_rows, summary = [], [], {}
    base_here = [b for b in BASELINES if b in runs]
    # raw Wilcoxon p per (metric, baseline), then Holm over the baselines within each metric
    raw = {key: {m: wilcoxon_p(*paired(runs, OURS, m, key)) for m in base_here} for key in ("online_err", "bwt")}
    adj = {key: holm(v) if v else {} for key, v in raw.items()}
    means = {m: float(np.mean([r["online_err"] for r in runs[m].values()])) for m in base_here + [OURS]}
    best_mean = min(means.values())
    for m in base_here + [OURS]:
        rs = [runs[m][i] for i in sorted(runs[m])]
        err = [r["online_err"] for r in rs]
        row = {
            "Method": m,
            "Online Err. (%)": ms(err),
            "Best (%)": f"{np.min(err):.2f}",
            "Gap to best (%)": f"{100.0 * (means[m] - best_mean) / best_mean:.2f}",
            "BWT (%)": ms([r["bwt"] for r in rs]),
            "Src. Forget. (%)": ms([r["src_forgetting"] for r in rs]),
            "Latency (ms/batch)": ms([r["latency_ms_mean"] for r in rs]),
            "Fwd-eq./batch": f"{np.mean([r['cost_per_batch'] for r in rs]):.2f}",
        }
        if m != OURS:
            o, b = paired(runs, OURS, m, "online_err")
            sym = verdict_from(adj["online_err"][m], float(np.median(o - b)), True, alpha)
            row["$p$ (Holm)"] = fmt_p(adj["online_err"][m])
            row["+/=/-"] = sym
            summary[m] = (sym, adj["online_err"][m])
            for key, lab in (("online_err", "Online error"), ("bwt", "BWT")):
                o2, b2 = paired(runs, OURS, m, key)
                w2, t2, l2 = wtl(o2, b2, METRICS[key], tie_tol)
                s2 = verdict_from(adj[key][m], float(np.median(o2 - b2)), METRICS[key], alpha)
                wtl_rows.append({"Baseline": m, "Metric": lab, "n": len(o2), "W/T/L": f"{w2}/{t2}/{l2}",
                                 "$\\Delta$ (Ours$-$base) [95% CI]": fmt_ci(o2 - b2),
                                 "$p$": fmt_p(raw[key][m]), "$p$ (Holm)": fmt_p(adj[key][m]), "Verdict": s2})
        else:
            row.update({"$p$ (Holm)": "--", "+/=/-": "--"})
        main_rows.append(row)
    main = pd.DataFrame(main_rows)
    wtl_df = pd.DataFrame(wtl_rows)
    if not wtl_df.empty:
        wtl_df = wtl_df.astype(object)
        tot = {s: int((wtl_df["Verdict"] == s).sum()) for s in "+=-"}
        wtl_df.loc[len(wtl_df)] = ["Total", "", "", "", "", "", "", f"{tot['+']}/{tot['=']}/{tot['-']} (+/=/-)"]
    main.to_csv(out / "main.csv", index=False)
    wtl_df.to_csv(out / "wtl.csv", index=False)

    # ---- ablation ---------------------------------------------------------------------
    abl_rows = []
    variants = sorted(k for k in runs if k.startswith(ABL_PREFIX)) + sorted(k for k in runs if k.startswith(DIAG_PREFIX))
    for m in [OURS] + variants:
        rs = [runs[m][i] for i in sorted(runs[m])]
        lab = ("Full SwarmCDA (ent.+div. fitness, re-diversification)" if m == OURS
               else m[len(ABL_PREFIX):] if m.startswith(ABL_PREFIX) else "Diagnostic: " + m[len(DIAG_PREFIX):])
        row = {"Variant": lab, "n": len(rs),
               "Online Err. (%)": ms([r["online_err"] for r in rs]), "BWT (%)": ms([r["bwt"] for r in rs]),
               "Latency (ms/batch)": ms([r["latency_ms_mean"] for r in rs]),
               "Fwd-eq./batch": f"{np.mean([r['cost_per_batch'] for r in rs]):.2f}"}
        if m == OURS:
            row.update({"$\\Delta$Err vs Full [95% CI]": "--", "$p$ (Wilcoxon)": "--", "+/=/-": "--"})
        else:
            o, b = paired(runs, OURS, m, "online_err")
            sym, p = verdict(o, b, True, alpha)
            row.update({"$\\Delta$Err vs Full [95% CI]": fmt_ci(b - o), "$p$ (Wilcoxon)": fmt_p(p), "+/=/-": sym})
        abl_rows.append(row)
    abl = pd.DataFrame(abl_rows)
    abl.to_csv(out / "ablation.csv", index=False)

    # ---- per-domain (canonical order 0) + figures ---------------------------------------
    pd_rows = {m: runs[m][0]["per_domain_err"] for m in runs if 0 in runs[m] and not m.startswith(ABL_PREFIX)}
    if pd_rows:
        order0 = runs[OURS][0]["order"]
        per_dom = pd.DataFrame(pd_rows, index=order0).T
        per_dom["Mean"] = per_dom.mean(axis=1)
        per_dom.round(2).to_csv(out / "per_domain.csv")
        fig, ax = plt.subplots(figsize=(8, 3.2))
        for m, v in pd_rows.items():
            ax.plot(range(len(v)), v, marker="o", ms=3, lw=2.2 if m == OURS else 1.1, label=m)
        ax.set_xticks(range(len(order0)))
        ax.set_xticklabels([o.replace("_", " ") for o in order0], rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Online error (%)")
        ax.set_title(f"{disp}: online error along the canonical domain order")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        save_fig(fig, out, "fig_per_domain")
    meths = [m for m in BASELINES + [OURS] if m in runs]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.boxplot([[r["online_err"] for r in runs[m].values()] for m in meths], showmeans=True)
    ax.set_xticks(range(1, len(meths) + 1))
    ax.set_xticklabels(meths)
    ax.set_ylabel("Mean online error (%)")
    ax.set_title(f"{disp}: distribution over {n} domain orders")
    plt.setp(ax.get_xticklabels(), rotation=20, fontsize=8)
    fig.tight_layout()
    save_fig(fig, out, "fig_err_box")
    trajectory_figure(runs, meths, disp, n, out)
    swarm_figure(runs, disp, out)
    search_figure(runs, disp, out)
    det = detector_stats(runs)
    pd.DataFrame([det]).to_csv(out / "detector.csv", index=False)

    # ---- numbers for the paper text (report/tables/ctta_numbers_<budget>.tex) ------------
    bk = bench.replace("_", "")

    def put(m: str, field: str, val: str) -> None:
        NUMS[f"{bk}@{short(m)}@{field}"] = val

    for m in base_here + [OURS] + variants:
        rs = [runs[m][i] for i in sorted(runs[m])]
        err = np.array([r["online_err"] for r in rs], float)
        put(m, "n", str(len(rs)))
        put(m, "err", tnum(err.mean()))
        put(m, "errsd", tnum(sd(err)))
        put(m, "best", tnum(err.min()))
        for fld, k in (("bwt", "bwt"), ("srcf", "src_forgetting"), ("lat", "latency_ms_mean")):
            v = np.array([r[k] for r in rs], float)
            put(m, fld, tnum(np.nanmean(v), 1 if fld == "lat" else 2))
            put(m, fld + "sd", tnum(sd(v), 1 if fld == "lat" else 2))
        put(m, "cost", tnum(np.mean([r["cost_per_batch"] for r in rs])))
        if m in means:
            put(m, "gap", tnum(100.0 * (means[m] - best_mean) / best_mean))
        if "eata_d_margin" in rs[0]:
            put(m, "sel", tnum(100.0 * np.mean([r["eata_selected_fraction"] for r in rs]), 1))
            put(m, "margin", f"{rs[0]['eata_d_margin']:.2f}")
    for m in base_here:
        for key, pre in (("online_err", ""), ("bwt", "b")):
            o2, b2 = paired(runs, OURS, m, key)
            w2, t2, l2 = wtl(o2, b2, METRICS[key], tie_tol)
            mu, lo, hi = boot_ci(o2 - b2)
            put(m, pre + "wtl", f"{w2}/{t2}/{l2}")
            put(m, pre + "d", tnum(mu, sign=True))
            put(m, pre + "ci", f"[{tnum(lo, sign=True)}, {tnum(hi, sign=True)}]")
            put(m, pre + "p", fmt_p(raw[key][m]))
            put(m, pre + "ph", fmt_p(adj[key][m]))
            put(m, pre + "v", verdict_from(adj[key][m], float(np.median(o2 - b2)), METRICS[key], alpha))
    for m in variants:
        o, b = paired(runs, OURS, m, "online_err")
        sym, p = verdict(o, b, True, alpha)
        mu, lo, hi = boot_ci(b - o)
        put(m, "ad", tnum(mu, sign=True))
        put(m, "adabs", tnum(abs(mu)))  # unsigned, for running text
        put(m, "aci", f"[{tnum(lo, sign=True)}, {tnum(hi, sign=True)}]")
        put(m, "ap", fmt_p(p))
        put(m, "av", sym)
    cnt = {k: sum(1 for m in base_here if summary[m][0] == k) for k in "+=-"}
    NUMS[f"{bk}@all@n"] = str(n)
    NUMS[f"{bk}@all@wtl"] = f"{cnt['+']}/{cnt['=']}/{cnt['-']}"
    finals = np.array([runs[OURS][i]["gbest_trace_every10"][-1] for i in sorted(runs[OURS])
                       if runs[OURS][i].get("gbest_trace_every10")], float)
    if len(finals):
        for j, nm in enumerate(("gH", "gM", "gA")):
            put(OURS, nm, tnum(finals[:, j].mean()))
        put(OURS, "atHmax", f"{100.0 * np.mean(finals[:, 0] >= 1.95):.0f}")
        # first logged batch at which >= 90% of the runs have lambda_H at its upper bound / lambda_A at zero
        tr = [np.asarray(runs[OURS][i]["gbest_trace_every10"], float) for i in sorted(runs[OURS])]
        L = min(len(t) for t in tr)
        tr = np.stack([t[:L] for t in tr])
        for nm, ok in (("hbatch", tr[:, :, 0] >= 1.95), ("abatch", tr[:, :, 2] <= 0.05)):
            hit = np.where(ok.mean(0) >= 0.9)[0]
            put(OURS, nm, str(int(hit[0]) * 10) if len(hit) else "--")
        put(OURS, "atAmin", f"{100.0 * np.mean(finals[:, 2] <= 0.05):.0f}")
    if meths and all(0 in runs[m] for m in meths):  # canonical order: per-domain winners
        pde = np.array([runs[m][0]["per_domain_err"] for m in meths], float)
        put(OURS, "pdwins", str(int((pde[meths.index(OURS)] <= pde.min(0) + 1e-9).sum())))
        put(OURS, "pddoms", str(pde.shape[1]))
        if "Tent" in meths:
            put("Tent", "pdfirst", tnum(pde[meths.index("Tent")][0], 0))
            put("Tent", "pdlast", tnum(pde[meths.index("Tent")][-1], 0))
    for fld, k, nd in (("flags", "flags/run", 1), ("bounds", "boundaries/run", 0), ("prec", "precision", 2),
                       ("rec", "recall", 2)):
        NUMS[f"{bk}@det@{fld}"] = tnum(det[k], nd)

    # ---- LaTeX ------------------------------------------------------------------------
    bud = "matched compute budget" if budget == "matched" else "default (published) hyper-parameters"
    tex = {
        "main": tex_table(main, f"RQ1--RQ3. {disp} continual test-time adaptation ({bud}), mean {PM} std over {n} independent runs "
                                f"(random domain orders, seeds 2026+run). Best: lowest error of a single run; Gap to best: "
                                f"(method mean $-$ best method mean) / best method mean; forgetting rate = max(0, $-$BWT). "
                                f"$p$ (Holm): two-sided Wilcoxon signed-rank test against SwarmCDA, Holm-adjusted over the "
                                f"{len(base_here)} baselines; +/=/-: SwarmCDA significantly better / no difference / worse ($p<{alpha}$).",
                          f"tab:ctta_{bench}_{budget}", "l" + "c" * (main.shape[1] - 1)),
        "wtl": tex_table(wtl_df, f"RQ1--RQ2. {disp}: Wilcoxon signed-rank Win/Tie/Loss of SwarmCDA against each baseline over {n} runs "
                                 f"(tie if $|\\Delta|\\le{tie_tol}$ pp). $\\Delta$: mean paired difference SwarmCDA $-$ baseline "
                                 f"(negative = lower error; positive BWT = less forgetting) with a 95\\% bootstrap confidence interval; "
                                 f"verdicts use the Holm-adjusted $p$.", f"tab:wtl_{bench}_{budget}", "llcccccc"),
        "ablation": tex_table(abl, f"RQ4. {disp}: ablation of the fitness function, swarm re-diversification and the search itself "
                                   f"over {n} runs (two-sided Wilcoxon $p$ against the full method, not adjusted because each variant answers a "
                                   f"separate question; $\\Delta$Err $>0$: the variant has higher error; +: the full method is "
                                   f"significantly better, -: the variant is). Diagnostic rows use information the real method does not have.",
                              f"tab:abl_{bench}_{budget}", "l" + "c" * (abl.shape[1] - 1)),
    }
    for k, v in tex.items():
        (out / f"{k}.tex").write_text(v)
        if export:
            d = ROOT / "report" / "tables"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"ctta_{bench}_{budget}_{k}.tex").write_text(v)
    if export:
        fdir = ROOT / "report" / "figures"
        for k in FIG_NAMES:
            for ext in ("pdf", "svg"):
                if (out / f"{k}.{ext}").exists():
                    (fdir / f"ctta_{bench}_{budget}_{k}.{ext}").write_bytes((out / f"{k}.{ext}").read_bytes())

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(f"\n===== {disp} | budget={budget} | {n} orders =====")
    print(main.to_string(index=False))
    print("\n" + wtl_df.to_string(index=False))
    print("\n" + abl.to_string(index=False))
    print("\ndetector:", {k: round(v, 3) if isinstance(v, float) else v for k, v in det.items()})
    summary["_detector"] = det
    summary["_n"] = n
    summary["_legacy"] = legacy
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks", default="cifar10c,cifar100c,office_home")
    ap.add_argument("--budget", default="matched", choices=["matched", "default"])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--tie-tol", type=float, default=0.05, help="|difference| in pp counted as a tie per order.")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()

    summaries = {}
    benches = [s.strip() for s in args.benchmarks.split(",") if s.strip()]
    for b in benches:
        if not (ROOT / "results" / "ctta" / b / args.budget).exists():
            print(f"(skip {b}: no results/ctta/{b}/{args.budget})")
            continue
        summaries[b] = analyze(b, args.budget, args.alpha, args.tie_tol, not args.no_export)

    if len(summaries) >= 1:
        rows = []
        for m in BASELINES:
            row = {"Baseline": m}
            for b, s in summaries.items():
                row[NAMES.get(b, b)] = f"{s[m][0]} ({fmt_p(s[m][1])})" if m in s else "--"
            rows.append(row)
        df = pd.DataFrame(rows).astype(object)
        cnt = {k: sum(1 for s in summaries.values() for m, v in s.items() if not m.startswith("_") and v[0] == k)
               for k in "+=-"}
        df.loc[len(df)] = ["+/=/- total"] + [""] * (df.shape[1] - 2) + [f"{cnt['+']}/{cnt['=']}/{cnt['-']}"]
        nruns = ", ".join(f"{NAMES.get(b, b)} {s['_n']}" for b, s in summaries.items())
        txt = tex_table(df, "RQ1. Wilcoxon signed-rank verdicts of SwarmCDA vs each baseline on mean online error, "
                            f"Holm-adjusted $p$ in brackets (+: SwarmCDA significantly better, =: no significant difference, "
                            f"-: worse; $p<{args.alpha}$; runs per benchmark: {nruns}).",
                        f"tab:ctta_summary_{args.budget}", "l" + "c" * (df.shape[1] - 1))
        print("\n===== Cross-benchmark summary =====\n" + df.to_string(index=False))
        if not args.no_export:
            (ROOT / "report" / "tables" / f"ctta_summary_{args.budget}.tex").write_text(txt)
        det = pd.DataFrame([{"Benchmark": NAMES.get(b, b), "Runs": s["_detector"]["runs"],
                             "Flags / run": f"{s['_detector']['flags/run']:.1f}",
                             "True boundaries / run": f"{s['_detector']['boundaries/run']:.0f}",
                             "Precision": f"{s['_detector']['precision']:.2f}", "Recall": f"{s['_detector']['recall']:.2f}"}
                            for b, s in summaries.items()])
        dtxt = tex_table(det, "RQ4. Label-free shift detector of SwarmCDA against the true domain boundaries: a flag is "
                              "correct if it falls within three batches after the first batch of a new domain.",
                         f"tab:detector_{args.budget}", "lccccc")
        print("\n===== Shift detector =====\n" + det.to_string(index=False))
        if not args.no_export:
            (ROOT / "report" / "tables" / f"ctta_detector_{args.budget}.tex").write_text(dtxt)
    latency_clean_table(benches, not args.no_export)
    tuning_table(not args.no_export)
    eata_margin_numbers()
    onestep_table(not args.no_export, args.alpha)
    onestep_table(not args.no_export, args.alpha, bench="office_home", bk="officehome")
    if summaries:
        cnt = {k: sum(1 for s in summaries.values() for m, v in s.items() if not m.startswith("_") and v[0] == k)
               for k in "+=-"}
        NUMS["all@all@wtl"] = f"{cnt['+']}/{cnt['=']}/{cnt['-']}"
        NUMS["all@all@n"] = str(min(s["_n"] for s in summaries.values()))
        NUMS["all@all@files"] = f"{sum(1 for d in ('ctta', 'ctta_latency') for p in (ROOT / 'results' / d).rglob('*__perm*.json') if 'synthetic' not in p.parts):,}"
        if not args.no_export:
            write_numbers(args.budget, interim=any(s["_n"] < 30 or s["_legacy"] for s in summaries.values()))


def write_numbers(budget: str, interim: bool) -> None:
    lines = ["% Generated by experiments/analyze_ctta.py -- do not edit by hand.",
             "% Used in the paper as \\res{benchmark}{method}{field}, e.g. \\res{cifar100c}{swarm}{err}.",
             "\\interimtrue" if interim else "\\interimfalse"]
    lines += [f"\\expandafter\\def\\csname r@{k}\\endcsname{{{v}}}" for k, v in sorted(NUMS.items())]
    path = ROOT / "report" / "tables" / f"ctta_numbers_{budget}.tex"
    path.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {len(NUMS)} numbers to {path.relative_to(ROOT)} (interim={interim})")


def latency_clean_table(benches: List[str], export: bool) -> None:
    """Per-batch latency measured with ONE process on ONE GPU (no other job on the machine)."""
    rows, diffs = [], {}
    for b in benches:
        d = ROOT / "results" / "ctta_latency" / b
        if not d.exists():
            continue
        runs = load(d)
        mdir = ROOT / "results" / "ctta" / b / "matched"
        shared = load(mdir) if mdir.exists() else {}
        for m in [x for x in BASELINES + [OURS, FIXED, RANDOM] if x in runs]:
            r = next(iter(runs[m].values()))
            med = r.get("latency_ms_median", r["latency_ms_mean"])
            q25, q75 = r.get("latency_ms_q25", float("nan")), r.get("latency_ms_q75", float("nan"))
            NUMS[f"{b.replace('_', '')}@{short(m)}@latclean"] = f"{med:.1f}"
            NUMS[f"{b.replace('_', '')}@{short(m)}@latcleanmean"] = f"{r['latency_ms_mean']:.1f}"
            if m in shared:  # mean of the main (two runs per machine) runs vs the clean mean
                sh = float(np.mean([x["latency_ms_mean"] for x in shared[m].values()]))
                diffs.setdefault(b, []).append((sh / r["latency_ms_mean"] - 1.0, sh - r["latency_ms_mean"]))
            rows.append({"Benchmark": NAMES.get(b, b), "Method": m.replace(ABL_PREFIX, ""),
                         "Median (ms/batch)": f"{med:.1f}", "IQR (ms)": f"[{q25:.1f}, {q75:.1f}]",
                         "Mean (ms/batch)": f"{r['latency_ms_mean']:.1f}",
                         "Fwd-eq./batch": f"{r['cost_per_batch']:.2f}", "Batches": r["n_batches"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    print("\n===== Clean latency (one process, one GPU) =====\n" + df.to_string(index=False))
    cif = [abs(r) for b in ("cifar10c", "cifar100c") for r, _ in diffs.get(b, [])]
    if cif:
        NUMS["all@lat@cifardiff"] = f"{100 * max(cif):.0f}"
    if diffs.get("office_home"):
        NUMS["all@lat@ohdiffms"] = f"{max(abs(a) for _, a in diffs['office_home']):.1f}"
    txt = tex_table(df, "RQ3. Per-batch latency measured alone on one NVIDIA T4 (one process, nothing else on the machine), "
                        "canonical domain order: median and interquartile range over the batches of the stream, and mean "
                        "(first batch excluded). CoTTA's times are bimodal (batches with and without augmentation), so "
                        "its mean is the comparable value.", "tab:latency_clean", "llccccc")
    if export:
        (ROOT / "report" / "tables" / "ctta_latency_clean.tex").write_text(txt)


def tuning_table(export: bool) -> None:
    """Design study on the held-out validation corruptions (never the 15 test corruptions)."""
    rows = []
    for b in ("cifar10c_val", "cifar100c_val"):
        runs = load(ROOT / "results" / "ctta" / b / "matched") if (ROOT / "results" / "ctta" / b / "matched").exists() else {}
        ref = "Tune: V0 current"
        if ref not in runs:
            continue
        for m in sorted(runs, key=lambda k: np.mean([r["online_err"] for r in runs[k].values()])):
            if not m.startswith("Tune: "):
                continue
            rs = list(runs[m].values())
            o, v = paired(runs, ref, m, "online_err")
            rows.append({"Validation set": b.replace("_val", "").replace("cifar10c", "CIFAR-10").replace("cifar100c", "CIFAR-100"),
                         "Variant": m[len("Tune: "):], "n": len(rs), "Online Err. (%)": ms([r["online_err"] for r in rs]),
                         "BWT (%)": ms([r["bwt"] for r in rs]),
                         "$\\Delta$ vs V0": "--" if m == ref else f"{np.mean(v - o):+.2f}"})
    if not rows:
        return
    df = pd.DataFrame(rows)
    print("\n===== Design study on validation corruptions =====\n" + df.to_string(index=False))
    txt = tex_table(df, "Design study of SwarmCDA on the four held-out validation corruptions (speckle noise, Gaussian blur, "
                        "spatter, saturate), which are not among the 15 test corruptions. V0 is the design evaluated in the paper.",
                    "tab:tuning", "llcccc")
    if export:
        (ROOT / "report" / "tables" / "ctta_tuning.tex").write_text(txt)


def eata_margin_numbers() -> None:
    """EATA with its ImageNet redundancy margin (epsilon = 0.05, the earlier runs of orders 0-9, archived in
    results/archive/legacy_eata_cotta/) vs the CIFAR margin (epsilon = 0.4) on the same orders.
    The earlier runs logged eata_selected_fraction divided by the number of steps twice, so the logged value is
    multiplied by grad_steps here (3 under the matched budget) to give the share of samples adapted on."""
    for b in ("cifar10c", "cifar100c", "office_home"):
        old_dir = ROOT / "results" / "archive" / "legacy_eata_cotta" / "ctta" / b / "matched"
        new_dir = ROOT / "results" / "ctta" / b / "matched"
        if not old_dir.exists() or not new_dir.exists():
            continue
        old, new = load(old_dir).get("EATA", {}), load(new_dir).get("EATA", {})
        ids = sorted(set(old) & set(new))
        if len(ids) < 2:
            continue
        bk = b.replace("_", "")
        eo = np.array([old[i]["online_err"] for i in ids], float)
        en = np.array([new[i]["online_err"] for i in ids], float)
        steps = [old[i].get("meta", {}).get("budget", {}).get("grad_steps", 1) for i in ids]
        sel_old = [old[i].get("eata_selected_fraction", float("nan")) * s for i, s in zip(ids, steps)]
        sel_new = [new[i].get("eata_selected_fraction", float("nan")) for i in ids]
        NUMS[f"{bk}@eataold@n"] = str(len(ids))
        NUMS[f"{bk}@eataold@runs"] = f"{ids[0]}--{ids[-1]}"
        NUMS[f"{bk}@eataold@err"] = tnum(eo.mean())
        NUMS[f"{bk}@eataold@errsd"] = tnum(sd(eo))
        NUMS[f"{bk}@eataold@sel"] = tnum(100.0 * np.nanmean(sel_old), 1)
        NUMS[f"{bk}@eatanew@err"] = tnum(en.mean())  # epsilon 0.4 on the same orders
        NUMS[f"{bk}@eatanew@sel"] = tnum(100.0 * np.nanmean(sel_new), 1)
        NUMS[f"{bk}@eataold@p"] = fmt_p(wilcoxon_p(eo, en))
        print(f"EATA {NAMES[b]} orders {ids[0]}-{ids[-1]}: eps 0.05 {eo.mean():.2f}% (adapted on "
              f"{100 * np.nanmean(sel_old):.1f}%) vs eps 0.4 {en.mean():.2f}% ({100 * np.nanmean(sel_new):.1f}%)")


ONESTEP = ["Tent", "SHOT-IM", "EATA"]


def _join(names: List[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def onestep_table(export: bool, alpha: float, bench: str = "cifar100c", bk: str = "cifar100c") -> None:
    """Budget check: do three Adam steps per batch (the matched budget) handicap the gradient baselines?
    Tent, SHOT-IM and EATA with ONE step per batch (results/ctta/<bench>/default/) vs SwarmCDA (Wilcoxon paired
    by order, Holm over the one-step baselines) and vs their own 3-step runs. Written only if the runs exist."""
    d1, d3 = ROOT / "results" / "ctta" / bench / "default", ROOT / "results" / "ctta" / bench / "matched"
    if not d1.exists() or not d3.exists():
        return
    one, mat = load(d1), load(d3)
    have = [m for m in ONESTEP if m in one and len(one[m]) >= 6]
    if not have or OURS not in mat:
        return
    comb = {OURS: mat[OURS], **{m + "@1": one[m] for m in have}}
    raw = {m: wilcoxon_p(*paired(comb, OURS, m + "@1", "online_err")) for m in have}
    adj = holm(raw)
    rows, verdicts = [], {}
    for m in have:
        for steps, src, key in ((3, mat, m), (1, comb, m + "@1")):
            if key not in src:
                continue
            rs = list(src[key].values())
            err = [r["online_err"] for r in rs]
            row = {"Method": m, "Steps/batch": steps, "n": len(rs), "Online Err. (%)": ms(err),
                   "BWT (%)": ms([r["bwt"] for r in rs]), "Fwd-eq./batch": f"{np.mean([r['cost_per_batch'] for r in rs]):.2f}",
                   "$\\Delta$ (Ours$-$base) [95% CI]": "--", "$p$ (Holm)": "--", "+/=/-": "--"}
            if steps == 1:
                o, b_ = paired(comb, OURS, key, "online_err")
                v = verdict_from(adj[m], float(np.median(o - b_)), True, alpha)
                verdicts[m] = v
                row.update({"$\\Delta$ (Ours$-$base) [95% CI]": fmt_ci(o - b_), "$p$ (Holm)": fmt_p(adj[m]), "+/=/-": v})
                k = f"{bk}@{short(m)}1@"
                NUMS[k + "n"], NUMS[k + "err"], NUMS[k + "errsd"] = str(len(rs)), tnum(np.mean(err)), tnum(sd(err))
                NUMS[k + "bwt"] = tnum(np.mean([r["bwt"] for r in rs]))
                mu, lo, hi = boot_ci(o - b_)
                NUMS[k + "d"], NUMS[k + "ph"], NUMS[k + "v"] = tnum(mu, sign=True), fmt_p(adj[m]), v
                NUMS[k + "dabs"] = tnum(abs(mu))
                NUMS[k + "ci"] = f"[{tnum(lo, sign=True)}, {tnum(hi, sign=True)}]"
                ob, bb = paired(comb, OURS, key, "bwt")  # forgetting, uncorrected (secondary question)
                NUMS[k + "bwtd"], NUMS[k + "bwtp"] = tnum(float(np.mean(ob - bb)), sign=True), fmt_p(wilcoxon_p(ob, bb))
                if FIXED in mat:  # does the fixed weighting (no search) also beat the one-step baseline?
                    fx, b1 = paired({"f": mat[FIXED], "b": one[m]}, "f", "b", "online_err")
                    NUMS[k + "fixedd"], NUMS[k + "fixedp"] = tnum(float(np.mean(fx - b1)), sign=True), fmt_p(wilcoxon_p(fx, b1))
                if m in mat:  # one vs three steps of the same baseline, paired by order
                    a3, a1 = paired({"3": mat[m], "1": one[m]}, "3", "1", "online_err")
                    NUMS[k + "vs3p"] = fmt_p(wilcoxon_p(a3, a1))
                if "eata_selected_fraction" in rs[0]:
                    NUMS[k + "sel"] = tnum(100.0 * np.mean([r["eata_selected_fraction"] for r in rs]), 1)
            rows.append(row)
    rs = list(mat[OURS].values())
    rows.append({"Method": OURS, "Steps/batch": "1 + 3 look-ahead", "n": len(rs),
                 "Online Err. (%)": ms([r["online_err"] for r in rs]), "BWT (%)": ms([r["bwt"] for r in rs]),
                 "Fwd-eq./batch": f"{np.mean([r['cost_per_batch'] for r in rs]):.2f}",
                 "$\\Delta$ (Ours$-$base) [95% CI]": "--", "$p$ (Holm)": "--", "+/=/-": "--"})
    df = pd.DataFrame(rows)
    print(f"\n===== {NAMES[bench]}: gradient baselines with one step per batch =====\n" + df.to_string(index=False))
    # one sentence for the paper whose wording follows the outcome
    errs = ", ".join(f"{m} {NUMS[f'{bk}@{short(m)}1@err']}\\%" for m in have)
    groups = {"+": [m for m in have if verdicts[m] == "+"], "=": [m for m in have if verdicts[m] == "="],
              "-": [m for m in have if verdicts[m] == "-"]}
    parts = [txt + _join(groups[k]) for k, txt in (("+", "remains significantly better than "),
                                                       ("=", "is not significantly different from "),
                                                       ("-", "is significantly worse than ")) if groups[k]]
    parts[0] = "SwarmCDA " + parts[0]
    NUMS[f"{bk}@onestep@errs"] = errs
    NUMS[f"{bk}@onestep@verdict"] = (", ".join(parts[:-1]) + " and " + parts[-1]) if len(parts) > 1 else parts[0]
    NUMS[f"{bk}@onestep@allplus"] = "yes" if len(groups["+"]) == len(have) else "no"
    NUMS[f"{bk}@onestep@n"] = str(min(len(one[m]) for m in have))
    txt = tex_table(df, f"RQ1, budget check on {NAMES[bench]}. Tent, SHOT-IM and EATA with three Adam steps per batch "
                        "(matched budget, main tables) and with one step per batch (their published setting), against "
                        "SwarmCDA at the matched budget. $\\Delta$, Holm-adjusted Wilcoxon $p$ (over the three one-step "
                        "baselines) and verdict are paired by run.", "tab:onestep" + ("" if bench == "cifar100c" else "-" + bk), "lcccccccc")
    if export:
        (ROOT / "report" / "tables" / ("ctta_onestep.tex" if bench == "cifar100c" else f"ctta_onestep_{bench}.tex")).write_text(txt)


if __name__ == "__main__":
    main()
