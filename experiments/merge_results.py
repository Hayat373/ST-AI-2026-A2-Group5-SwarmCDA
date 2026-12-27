"""Merge the results zips of the run notebooks (notebooks/runs/*.ipynb) into results/ and report coverage.

    python experiments/merge_results.py results_*.zip
    python experiments/merge_results.py --check            # coverage report only, nothing is changed

What it does, for every zip:
  * extracts only run logs (results/ctta/**/*.json, results/ctta_latency/**/*.json) and env_*.txt files,
    nothing else, and only below results/;
  * an existing EATA or CoTTA log made with the earlier settings (no 'eata_d_margin' / 'cotta_n_aug' key)
    is MOVED to results/archive/legacy_eata_cotta/ before the new log takes its place (nothing is deleted);
  * an existing current log is never overwritten (a differing duplicate is reported).
Then it prints which planned runs are still missing, per benchmark and method.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ARCHIVE = RES / "archive" / "legacy_eata_cotta"

MAIN = ["Source-Only", "BN-Adapt", "Tent", "SHOT-IM", "EATA", "CoTTA", "SwarmCDA (Ours)"]
ABL = ["Abl: Entropy-only fitness", "Abl: Static PSO (no re-div)", "Abl: Entropy-only + Static",
       "Abl: Fixed weights (no PSO)", "Abl: Random search (same E)"]
ORACLE = ["Diag: Oracle re-div (true boundaries)"]
LATENCY = ["Source-Only", "BN-Adapt", "Tent", "SHOT-IM", "EATA", "CoTTA", "SwarmCDA (Ours)",
           "Abl: Fixed weights (no PSO)", "Abl: Random search (same E)"]
TUNE = ["Tune: V0 current", "Tune: Fixed weights", "Tune: V1 anchor floor", "Tune: V2 stability fitness",
        "Tune: V3 next-batch fitness", "Tune: V4 fast shift detector", "Tune: V5 = V1+V3+V4", "Tune: V6 = V2+V3+V4"]
# (results sub-folder, methods, orders) of the complete plan
PLAN = [("ctta/cifar10c/matched", MAIN + ABL, range(30)),
        ("ctta/cifar100c/matched", MAIN + ABL + ORACLE, range(30)),
        ("ctta/office_home/matched", MAIN + ABL + ORACLE, range(30)),
        ("ctta/cifar10c_val/matched", TUNE, range(5)),
        ("ctta/cifar100c_val/matched", TUNE, range(5)),
        ("ctta_latency/cifar10c", LATENCY, [0]),
        ("ctta_latency/cifar100c", LATENCY, [0]),
        ("ctta_latency/office_home", LATENCY, [0]),
        # budget check: gradient baselines with one gradient step per batch
        ("ctta/cifar100c/default", ["Tent", "SHOT-IM", "EATA"], range(30)),
        ("ctta/office_home/default", ["Tent", "SHOT-IM", "EATA"], range(30))]
# Revision (notebooks/revision/): every baseline at its published setting, SAR, RoTTA,
# SwarmCDA-S, standard 10k streams, gradual / recurring shifts, ImageNet-C.
PUB10 = ["Tent", "SHOT-IM", "EATA", "CoTTA", "SAR", "RoTTA", "SwarmCDA-S (stable fitness)"]
PUB100 = ["EATA", "CoTTA", "SAR", "RoTTA", "SwarmCDA-S (stable fitness)"]
LONG = ["Source-Only", "BN-Adapt", "Tent", "SHOT-IM", "EATA", "CoTTA", "SAR", "RoTTA", "SwarmCDA (Ours)",
        "SwarmCDA-S (stable fitness)", "Abl: Fixed weights (no PSO)"]
VIT = ["Source-Only", "Tent", "SHOT-IM", "EATA", "SAR", "SwarmCDA (Ours)", "SwarmCDA-S (stable fitness)",
       "Abl: Fixed weights (no PSO)"]
REVISION = [("ctta/cifar10c/published", PUB10, range(10)),
            ("ctta/cifar100c/published", PUB100, range(20)),
            ("ctta/cifar100c_full/published", LONG, range(4)),
            ("ctta/cifar10c_full/published", LONG, [0]),
            ("ctta/cifar100c_gradual/published", LONG, range(2)),
            ("ctta/cifar100c_recurring/published", LONG, range(2)),
            ("ctta/imagenetc/published", LONG, range(3)),
            ("ctta/imagenetc_vit/published", VIT, range(2))]
PLAN += REVISION
# reported, but not required for "All planned runs are present."
OPTIONAL = {"ctta/office_home/default"} | {sub for sub, _, _ in REVISION}
LEGACY_KEY = {"EATA": "eata_d_margin", "CoTTA": "cotta_n_aug"}
RUN_RE = re.compile(r"(?:^|/)results/((?:ctta|ctta_latency)/[A-Za-z0-9_]+(?:/matched|/default|/published)?/[a-z0-9_]+__perm\d+\.json)$")
ENV_RE = re.compile(r"(?:^|/)results/(env_[A-Za-z0-9_-]+\.txt)$")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def is_legacy(rec: dict) -> bool:
    key = LEGACY_KEY.get(rec.get("method", ""))
    return key is not None and key not in rec


def merge_zip(zpath: Path, stats: dict) -> None:
    with zipfile.ZipFile(zpath) as zf:
        for name in zf.namelist():
            m_env = ENV_RE.search(name)
            if m_env:
                (RES / m_env.group(1)).write_bytes(zf.read(name))
                continue
            m = RUN_RE.search(name)
            if not m:
                continue
            rel = m.group(1)
            data = zf.read(name)
            try:
                rec = json.loads(data)
            except json.JSONDecodeError:
                stats["bad"].append(f"{zpath.name}:{name}")
                continue
            if "online_err" not in rec or "perm_id" not in rec:
                stats["bad"].append(f"{zpath.name}:{name}")
                continue
            dst = RES / rel
            if dst.exists():
                old = json.loads(dst.read_bytes())
                if is_legacy(old) and not is_legacy(rec):
                    arch = ARCHIVE / rel
                    arch.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst), str(arch))
                    stats["archived"] += 1
                elif dst.read_bytes() == data:
                    stats["same"] += 1
                    continue
                else:
                    stats["conflict"].append(f"{rel} (kept the existing file; {zpath.name} has another version)")
                    continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            stats["new"] += 1


def coverage() -> bool:
    complete = True
    print("\nCoverage of the run plan (missing runs are listed):")
    for sub, methods, orders in PLAN:
        d = RES / sub
        miss, legacy = [], []
        for m in methods:
            ids = [p for p in orders if not (d / f"{slug(m)}__perm{p:02d}.json").exists()]
            if ids:
                miss.append(f"{m}: orders {compact(ids)}")
            if m in LEGACY_KEY:
                old = [p for p in orders if (d / f"{slug(m)}__perm{p:02d}.json").exists()
                       and is_legacy(json.loads((d / f"{slug(m)}__perm{p:02d}.json").read_text()))]
                if old:
                    legacy.append(f"{m}: orders {compact(old)} are from BEFORE the fixes (re-run needed)")
        n_exp = len(methods) * len(list(orders))
        n_have = sum((d / f"{slug(m)}__perm{p:02d}.json").exists() for m in methods for p in orders)
        status = "complete" if not miss and not legacy else "INCOMPLETE"
        if sub in OPTIONAL and status != "complete":
            status, miss = "optional, not run yet" if n_have == 0 else "INCOMPLETE (optional)", miss if n_have else []
        else:
            complete &= status == "complete"
        print(f"  {sub:30s} {n_have:4d}/{n_exp:<4d} {status}")
        for line in miss + legacy:
            print(f"      - {line}")
    return complete


def compact(ids) -> str:
    ids, out, i = sorted(ids), [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(f"{ids[i]}" if i == j else f"{ids[i]}-{ids[j]}")
        i = j + 1
    return ", ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zips", nargs="*", type=Path, help="results zips written by the run notebooks")
    ap.add_argument("--check", action="store_true", help="only print the coverage report")
    args = ap.parse_args()
    if not args.check:
        stats = {"new": 0, "same": 0, "archived": 0, "bad": [], "conflict": []}
        for z in args.zips:
            if not z.exists():
                print(f"not found: {z}")
                continue
            before = stats["new"]
            merge_zip(z, stats)
            print(f"{z.name}: {stats['new'] - before} new run logs")
        print(f"\nnew: {stats['new']}, identical duplicates skipped: {stats['same']}, "
              f"old EATA/CoTTA logs moved to {ARCHIVE.relative_to(ROOT)}: {stats['archived']}")
        for line in stats["bad"]:
            print("  skipped (not a readable run log):", line)
        for line in stats["conflict"]:
            print("  CONFLICT:", line)
    done = coverage()
    print("\nAll planned runs are present." if done else
          "\nSome runs are missing: resume the notebook that covers them (finished runs are skipped).")
    print("Next: python experiments/analyze_ctta.py --benchmarks cifar10c,cifar100c,office_home --budget matched\n"
          "      python experiments/analyze_revision.py        (revision tables: published settings, long streams)")


if __name__ == "__main__":
    main()
