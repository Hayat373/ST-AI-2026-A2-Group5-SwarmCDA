"""Tables, figures and text macros for the pre-submission revision runs.

Reads results/ctta/<tag>/published/*.json (written by the notebooks in notebooks/revision/) and, for the paper
protocol (2,000 streamed + 1,000 held-out images per corruption), completes them with the budget-independent
runs that already exist:
    Source-Only, BN-Adapt, SwarmCDA, fixed weights, random search  <- results/ctta/<bench>/matched
    Tent, SHOT-IM with one Adam step (identical to their published CIFAR setting) <- results/ctta/<bench>/default
Missing settings or methods are skipped, so the script can be run on partial results.

Writes to report/tables/ (LaTeX, booktabs; at most 8 columns per table) and report/figures/:
  rev_main_<bench>.tex     main comparison at the published settings (review exp. 1, 2, 4): n, online error,
                           BWT, forward-pass equivalents, paired difference to SwarmCDA with 95% bootstrap CI,
                           Holm-adjusted Wilcoxon p over the baselines and +/=/- verdict
  rev_long.tex             online error on the long streams: standard 10,000-image streams, gradual and recurring
                           shifts, ImageNet-C (review exp. 3, 5)
  rev_recurring.tex        online error in the first, middle and last round of the recurring stream
  rev_search.tex           does the search beat fixed weights? SwarmCDA, SwarmCDA-S, random search vs fixed
                           weights, with the final global-best weights (review exp. 4)
  rev_numbers.tex          every number for the text as \\rev{<setting>}{<method>}{<field>}
  rev_recurring.{pdf,svg}  error per round of the recurring stream

    python experiments/analyze_revision.py
    python experiments/analyze_revision.py --results-root <other results/ folder> --out-dir <folder>
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from analyze_ctta import PM, boot_ci, fmt_p, holm, load, paired, save_fig, tex_table, tnum, wilcoxon_p

import matplotlib.pyplot as plt  # noqa: E402  (backend set by analyze_ctta)

ROOT = Path(__file__).resolve().parents[1]
OURS = "SwarmCDA (Ours)"
STABLE = "SwarmCDA-S (stable fitness)"
FIXED = "Abl: Fixed weights (no PSO)"
RANDOM = "Abl: Random search (same E)"
BASELINES = ["Source-Only", "BN-Adapt", "Tent", "SHOT-IM", "EATA", "CoTTA", "SAR", "RoTTA"]
LABEL = {OURS: "SwarmCDA", STABLE: "SwarmCDA-S (stable fitness)", FIXED: "Fixed weights (anchored IM)",
         RANDOM: "Random search (same $E$)"}
# how each method is run at its published setting (CIFAR / ImageNet)
SETTING = {"Source-Only": "--", "BN-Adapt": "BN stats", "Tent": "1 step", "SHOT-IM": "1 step", "EATA": "1 step, SGD",
           "CoTTA": "32 aug.", "SAR": "SAM, 1 step", "RoTTA": "memory 64", OURS: "$E$=4", STABLE: "$E$=4", FIXED: "1 step"}
PAPER_FALLBACK = (("matched", ["Source-Only", "BN-Adapt", OURS, FIXED, RANDOM]), ("default", ["Tent", "SHOT-IM"]))
LONG = [("cifar10c_full", "CIFAR-10-C 10k"), ("cifar100c_full", "CIFAR-100-C 10k"),
        ("cifar100c_gradual", "CIFAR-100-C gradual"), ("cifar100c_recurring", "CIFAR-100-C recurring"),
        ("imagenetc", "ImageNet-C"), ("imagenetc_vit", "ImageNet-C ViT-B/16")]
NAMES = {"cifar10c": "CIFAR-10-C", "cifar100c": "CIFAR-100-C", "synthetic": "Synthetic"}
NUMS: Dict[str, str] = {}


def key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def put(setting: str, method: str, field: str, val: str) -> None:
    NUMS[f"{key(setting)}@{key(LABEL.get(method, method))}@{field}"] = val


def get_runs(res: Path, tag: str, paper: bool) -> Dict[str, Dict[int, dict]]:
    runs = load(res / "ctta" / tag / "published") if (res / "ctta" / tag / "published").exists() else {}
    if paper:
        for budget, methods in PAPER_FALLBACK:
            d = res / "ctta" / tag / budget
            if not d.exists():
                continue
            other = load(d)
            for m in methods:
                if m not in runs and m in other:
                    runs[m] = other[m]
    return runs


def vals(runs, m: str, k: str) -> np.ndarray:
    return np.array([runs[m][i].get(k, np.nan) for i in sorted(runs[m])], float)


def ms(v: np.ndarray) -> str:
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return "--"
    return f"{v.mean():.2f} {PM} {v.std(ddof=1) if len(v) > 1 else 0.0:.2f}"


def main_table(runs, bench: str, alpha: float, out: Path) -> None:
    disp = NAMES.get(bench, bench)
    if OURS not in runs:
        print(f"[{bench}] no SwarmCDA runs: main table skipped")
        return
    base = [m for m in BASELINES if m in runs]
    raw = {m: wilcoxon_p(*paired(runs, OURS, m, "online_err")) for m in base}
    adj = holm(raw) if raw else {}
    rows = []
    for m in base + [m for m in (FIXED, OURS, STABLE) if m in runs]:
        err = vals(runs, m, "online_err")
        row = {"Method": LABEL.get(m, m), "Setting": SETTING.get(m, ""), "$n$": len(err), "Online err. (%)": ms(err),
               "BWT (%)": ms(vals(runs, m, "bwt")), "Fwd-eq.": f"{np.nanmean(vals(runs, m, 'cost_per_batch')):.1f}"}
        put(bench, m, "n", str(len(err)))
        put(bench, m, "err", tnum(np.nanmean(err)))
        put(bench, m, "errsd", tnum(np.nanstd(err, ddof=1) if len(err) > 1 else 0.0))
        put(bench, m, "bwt", tnum(np.nanmean(vals(runs, m, "bwt"))))
        put(bench, m, "cost", tnum(np.nanmean(vals(runs, m, "cost_per_batch")), 1))
        if m == OURS:
            row.update({"$\\Delta$ to SwarmCDA [95% CI]": "--", "$p$ (Holm)": "--"})
        else:
            o, b = paired(runs, OURS, m, "online_err")
            mu, lo, hi = boot_ci(b - o)
            p = adj.get(m, wilcoxon_p(o, b))
            sym = "=" if not np.isfinite(p) or p >= alpha else ("+" if np.median(o - b) < 0 else "-")
            row["$\\Delta$ to SwarmCDA [95% CI]"] = (f"{mu:+.2f} [{lo:+.2f}, {hi:+.2f}] ({len(o)})" if np.isfinite(mu) else "--")
            row["$p$ (Holm)"] = f"{fmt_p(p)} {sym}"
            put(bench, m, "d", tnum(mu, sign=True))
            put(bench, m, "ci", f"[{tnum(lo, sign=True)}, {tnum(hi, sign=True)}]")
            put(bench, m, "p", fmt_p(p))
            put(bench, m, "v", sym)
        rows.append(row)
    df = pd.DataFrame(rows)
    nb = len(base)
    cap = (f"{disp}, every baseline at its published setting (one update per batch; EATA with SGD; CoTTA with 32 "
           f"augmentations), 2,000 streamed and 1,000 held-out images per corruption, mean {PM} std over $n$ domain "
           f"orders. Fwd-eq.: measured forward-pass equivalents per batch. $\\Delta$: mean paired difference "
           f"method $-$ SwarmCDA in online error (positive: SwarmCDA better) with 95\\% bootstrap CI and the number of "
           f"paired orders; $p$: two-sided Wilcoxon signed-rank test, Holm-adjusted over the {nb} baselines "
           f"(unadjusted for the SwarmCDA variants); +/=/-: SwarmCDA significantly better / no difference / worse.")
    (out / f"rev_main_{bench}.tex").write_text(tex_table(df, cap, f"tab:rev_main_{bench}", "llccccc" + "c"))
    print(f"\n===== {disp}: published settings =====\n" + df.to_string(index=False))


def long_table(res: Path, out: Path) -> None:
    cols, data = [], {}
    for tag, lab in LONG:
        runs = get_runs(res, tag, paper=False)
        if not runs:
            continue
        cols.append(lab)
        best = min(np.nanmean(vals(runs, m, "online_err")) for m in runs)
        for m in BASELINES + [OURS, STABLE, FIXED]:
            if m not in runs:
                continue
            err = vals(runs, m, "online_err")
            cell = ms(err) if len(err) > 1 else f"{err.mean():.2f}"
            if abs(np.nanmean(err) - best) < 1e-9:
                cell = f"\\textbf{{{cell}}}"
            data.setdefault(m, {})[lab] = cell
            put(tag, m, "err", tnum(np.nanmean(err)))
            put(tag, m, "n", str(len(err)))
        if OURS in runs:
            for m in BASELINES + [STABLE, FIXED]:
                if m in runs:
                    o, b = paired(runs, OURS, m, "online_err")
                    put(tag, m, "p", fmt_p(wilcoxon_p(o, b)) if len(o) >= 6 else "--")
        put(tag, "all", "n", str(max(len(v) for v in runs.values())))
    if not cols:
        print("no long-stream results yet")
        return
    df = pd.DataFrame([{"Method": LABEL.get(m, m), **{c: data[m].get(c, "--") for c in cols}} for m in data])
    cap = ("Online error (\\%) on the long streams, mean $\\pm$ std over the domain orders that were run (a single "
           "number: canonical order only). 10k: all 10,000 images of every corruption at severity 5 (750 batches of "
           "200); gradual: severity 1-2-3-4-5-4-3-2-1 within every corruption, 1,000 images per segment; recurring: "
           "the 15-corruption sequence visited 10 times with 1,000 new images per visit; ImageNet-C: ResNet-50, "
           "5,000 images per corruption, batch 64; ViT-B/16: the same stream with a ViT-B/16 (LayerNorm parameters "
           "adapted; BN-Adapt and RoTTA need BN layers, CoTTA with 32 augmentations exceeds the compute limit: --). "
           "Bold: lowest mean error in the column.")
    (out / "rev_long.tex").write_text(tex_table(df, cap, "tab:rev_long", "l" + "c" * len(cols)))
    print("\n===== long streams =====\n" + df.to_string(index=False))


def recurring(res: Path, out: Path, fig_dir: Path) -> None:
    runs = get_runs(res, "cifar100c_recurring", paper=False)
    if not runs:
        return
    rows, curves = [], {}
    for m in BASELINES + [OURS, STABLE, FIXED]:
        if m not in runs:
            continue
        per = []
        for r in runs[m].values():
            R = int(r.get("rounds", 1))
            e = np.asarray(r["per_domain_err"], float)
            if R < 2 or len(e) % R:
                continue
            per.append(e.reshape(R, -1).mean(1))
        if not per:
            continue
        P = np.stack(per)
        curves[m] = P.mean(0)
        R = P.shape[1]
        row = {"Method": LABEL.get(m, m), "$n$": P.shape[0], "Round 1": f"{P[:, 0].mean():.2f}"}
        if 1 < R // 2 < R:
            row[f"Round {R // 2}"] = f"{P[:, R // 2 - 1].mean():.2f}"
        row[f"Round {R}"] = f"{P[:, -1].mean():.2f}"
        row["Last $-$ first"] = f"{(P[:, -1] - P[:, 0]).mean():+.2f}"
        rows.append(row)
        put("recurring", m, "first", tnum(P[:, 0].mean()))
        put("recurring", m, "last", tnum(P[:, -1].mean()))
        put("recurring", m, "drift", tnum((P[:, -1] - P[:, 0]).mean(), sign=True))
    if not rows:
        return
    df = pd.DataFrame(rows)
    cap = ("CIFAR-100-C recurring shift: online error (\\%) in the first, middle and last visit of the 15-corruption "
           "sequence (1,000 new images per corruption and visit). A positive last $-$ first difference means that the "
           "method degrades as the stream goes on (error accumulation or collapse).")
    (out / "rev_recurring.tex").write_text(tex_table(df, cap, "tab:rev_recurring", "l" + "c" * (df.shape[1] - 1)))
    # Sized for one IEEE column (3.5 in) so the fonts print at about 8 pt; the legend sits below the axes,
    # outside the plot, so it does not cover the curves. Marker shapes keep lines apart beyond ten colors.
    fig, ax = plt.subplots(figsize=(3.5, 2.85))
    markers = "osD^vP*Xh<>"
    colors = list(plt.get_cmap("tab10").colors) + [(0.0, 0.0, 0.0)]  # eleven distinct colors
    short = {STABLE: "SwarmCDA-S", FIXED: "Fixed weights"}
    for i, (m, c) in enumerate(curves.items()):
        ax.plot(np.arange(1, len(c) + 1), c, marker=markers[i % len(markers)], ms=3, color=colors[i % len(colors)],
                lw=2.0 if m in (OURS, STABLE) else 1.0, label=short.get(m, LABEL.get(m, m)))
    ax.set_xlabel("Visit of the corruption sequence", fontsize=8)
    ax.set_ylabel("Online error (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_xticks(np.arange(1, max(len(c) for c in curves.values()) + 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False,
              handlelength=1.6, columnspacing=0.8)
    fig.tight_layout()
    for ext in ("pdf", "svg", "png"):  # tight crop so the space reserved for the legend below the axes is not wasted
        fig.savefig(fig_dir / f"rev_recurring.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("\n===== recurring =====\n" + df.to_string(index=False))


def search_table(res: Path, benches: List[str], alpha: float, out: Path) -> None:
    rows = []
    for bench in benches:
        runs = get_runs(res, bench, paper=True)
        if FIXED not in runs:
            continue
        for m in (OURS, STABLE, RANDOM):
            if m not in runs:
                continue
            o, f = paired(runs, m, FIXED, "online_err")
            mu, lo, hi = boot_ci(o - f)
            p = wilcoxon_p(o, f)
            sym = "=" if p >= alpha else ("+" if np.median(o - f) < 0 else "-")
            fin = [runs[m][i]["gbest_trace_every10"][-1] for i in sorted(runs[m]) if runs[m][i].get("gbest_trace_every10")]
            fin = np.array(fin, float) if fin else np.full((1, 3), np.nan)
            rows.append({"Benchmark": NAMES.get(bench, bench), "Search": LABEL.get(m, m), "$n$": len(o),
                         "Online err. (%)": ms(vals(runs, m, "online_err")),
                         "$\\Delta$ to fixed [95% CI]": f"{mu:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                         "$p$": f"{fmt_p(p)} {sym}",
                         "final $g^*$ ($\\lambda_H, \\lambda_M, \\lambda_A$)": "(" + ", ".join(f"{v:.2f}" for v in fin.mean(0)) + ")"})
            put(bench, m, "dfix", tnum(mu, sign=True))
            put(bench, m, "dfixci", f"[{tnum(lo, sign=True)}, {tnum(hi, sign=True)}]")
            put(bench, m, "pfix", fmt_p(p))
            put(bench, m, "vfix", sym)
            for j, nm in enumerate(("gH", "gM", "gA")):
                put(bench, m, nm, tnum(fin[:, j].mean()))
            if np.isfinite(fin).all():
                put(bench, m, "atHmax", f"{100 * np.mean(fin[:, 0] >= 1.95):.0f}")
    if not rows:
        return
    df = pd.DataFrame(rows)
    cap = ("Does the search beat a fixed weighting? Each search variant against the fixed weighting "
           "$\\lambda^{(0)}=(1,1,0.5)$ (one update per batch, no search) on the same domain orders. $\\Delta$: mean paired "
           "difference in online error (negative: the search is better); $p$: two-sided Wilcoxon signed-rank test "
           "(+: the search is significantly better, -: worse). SwarmCDA-S scores the candidates on the next batch, adds "
           "a prediction-stability penalty to the fitness and keeps $\\lambda_A\\ge 0.5$. Last column: mean global-best "
           "weights at the end of the stream.")
    (out / "rev_search.tex").write_text(tex_table(df, cap, "tab:rev_search", "llcccccc"))
    print("\n===== search vs fixed weights =====\n" + df.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks", default="cifar10c,cifar100c", help="Benchmarks of the paper protocol.")
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    ap.add_argument("--out-dir", default=str(ROOT / "report" / "tables"))
    ap.add_argument("--fig-dir", default=str(ROOT / "report" / "figures"))
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    res, out, fig_dir = Path(args.results_root), Path(args.out_dir), Path(args.fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    benches = [b for b in args.benchmarks.split(",") if b]
    for b in benches:
        main_table(get_runs(res, b, paper=True), b, args.alpha, out)
    long_table(res, out)
    recurring(res, out, fig_dir)
    search_table(res, benches, args.alpha, out)
    lines = ["% generated by experiments/analyze_revision.py: \\rev{setting}{method}{field}",
             "\\providecommand{\\rev}[3]{\\csname rev@#1@#2@#3\\endcsname}"]
    for k, v in sorted(NUMS.items()):
        lines.append(f"\\expandafter\\def\\csname rev@{k}\\endcsname{{{v}}}")
    (out / "rev_numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {len(NUMS)} numbers to {out / 'rev_numbers.tex'}")


if __name__ == "__main__":
    main()
