"""Online continual test-time adaptation benchmark: SwarmCDA vs SOTA baselines + ablations.

Each (method, domain-order) run is saved to its own JSON file, so an interrupted Colab /
Kaggle session can simply be restarted: finished runs are skipped.

Examples
--------
CPU smoke test (2 minutes):
    python experiments/run_ctta.py --benchmark synthetic --n-perms 3

CIFAR-10-C, 10 domain orders, matched compute budget, main methods + ablations:
    python experiments/run_ctta.py --benchmark cifar10c --data-root data --n-perms 10 \
        --budget matched --suite all

Split 10 orders over two sessions:
    ... --perm-start 0 --perm-end 5      and later      ... --perm-start 5 --perm-end 10

Revision runs (pre-submission review), every baseline at its published setting:
    --budget published --suite revision                          -> results/ctta/<bench>/published
    --protocol full      (all 10,000 images per corruption)       -> results/ctta/<bench>_full/published
    --protocol gradual   (severity 1..5..1 in every corruption)   -> results/ctta/<bench>_gradual/published
    --protocol recurring (sequence visited --rounds times)        -> results/ctta/<bench>_recurring/published
    --benchmark imagenetc --data-root <folder with ImageNet-C>    -> results/ctta/imagenetc/published
    --benchmark imagenetc_vit (same data, ViT-B/16 backbone)      -> results/ctta/imagenetc_vit/published
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ctta.benchmarks import build_benchmark
from src.ctta.methods import OptimConfig
from src.ctta.runner import (ABLATIONS, DIAGNOSTICS, MAIN_METHODS, REVISION_METHODS, TUNE_VARIANTS, build_method,
                             make_budget, run_stream)
from src.ctta.swarm_online import SwarmOnlineConfig


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=["cifar10c", "cifar100c", "office_home", "synthetic", "cifar10c_val", "cifar100c_val", "imagenetc", "imagenetc_vit"])
    ap.add_argument("--data-root", default="data", help="Folder holding CIFAR-10-C/ or CIFAR-100-C/ (CIFAR only).")
    ap.add_argument("--cache-dir", default="data/cache/office_home", help="Cached features (Office-Home only).")
    ap.add_argument("--model-dir", default="", help="Where RobustBench stores checkpoints (default <data-root>/models).")
    ap.add_argument("--n-perms", type=int, default=10, help="Number of domain orders (>= 10 for the paper).")
    ap.add_argument("--perm-start", type=int, default=0)
    ap.add_argument("--perm-end", type=int, default=-1, help="Exclusive; -1 = n-perms.")
    ap.add_argument("--perms", default="", help="Comma-separated order ids to run (overrides --perm-start/--perm-end).")
    ap.add_argument("--order-seed", type=int, default=2026)
    ap.add_argument("--budget", default="matched", choices=["matched", "default", "published"])
    ap.add_argument("--suite", default="all", choices=["main", "ablation", "all", "tune", "revision"])
    ap.add_argument("--protocol", default="paper", choices=["paper", "full", "gradual", "recurring"],
                    help="CIFAR-C stream protocol (see src/ctta/benchmarks.py); ImageNet-C is always 'full'.")
    ap.add_argument("--seg-size", type=int, default=1000, help="Images per segment (gradual / recurring).")
    ap.add_argument("--rounds", type=int, default=10, help="Visits of the corruption sequence (recurring).")
    ap.add_argument("--no-matrix", action="store_true",
                    help="Skip the held-out accuracy matrix (BWT); automatic for every protocol except 'paper'.")
    ap.add_argument("--methods", default="", help="Comma-separated subset of method names (overrides --suite).")
    ap.add_argument("--n-eval", type=int, default=1000, help="Held-out images per corruption for BWT (CIFAR).")
    ap.add_argument("--n-stream", type=int, default=0, help="Stream images per corruption (0 = all remaining).")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = 200 (CIFAR) / 64 (features).")
    ap.add_argument("--particles", type=int, default=8)
    ap.add_argument("--evals-per-batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check-batches", type=int, default=0,
                    help="pre-run check: stop every stream after this many batches, no accuracy matrix")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    imnet = args.benchmark.startswith("imagenetc")
    protocol = "full" if imnet else args.protocol
    tag = args.benchmark + ("" if protocol == "paper" or imnet else f"_{protocol}")
    eval_matrix = protocol == "paper" and not args.no_matrix and not args.check_batches
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "results" / "ctta" / tag / args.budget
    out_dir.mkdir(parents=True, exist_ok=True)

    swarm_cfg = SwarmOnlineConfig(num_particles=args.particles, evals_per_batch=args.evals_per_batch)
    optim_cfg = OptimConfig(lr=args.lr)
    budget = make_budget(args.budget, swarm_cfg)
    if args.methods:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        methods = (REVISION_METHODS if args.suite == "revision" else []) + (
            MAIN_METHODS if args.suite in ("main", "all") else []) + (
            list(ABLATIONS) if args.suite in ("ablation", "all") else []) + (
            list(TUNE_VARIANTS) if args.suite == "tune" else [])

    print(f"device={device} budget={budget} methods={methods}", flush=True)
    bench = build_benchmark(args.benchmark, device, data_root=args.data_root, cache_dir=args.cache_dir,
                            n_eval=args.n_eval, n_stream=args.n_stream, batch_size=args.batch_size,
                            model_dir=args.model_dir, protocol=protocol, seg_size=args.seg_size, rounds=args.rounds)
    orders = bench.orders(args.n_perms, args.order_seed)
    if len(orders) < args.n_perms:
        print(f"NOTE: only {len(orders)} distinct orders exist for {args.benchmark}.", flush=True)
    end = len(orders) if args.perm_end < 0 else min(args.perm_end, len(orders))

    meta = {
        "benchmark": args.benchmark, "budget": asdict(budget), "swarm_config": asdict(swarm_cfg),
        "optim_config": asdict(optim_cfg), "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or platform.machine(),
        "torch": torch.__version__, "python": platform.python_version(),
        "n_stream": args.n_stream, "n_eval": args.n_eval if eval_matrix else 0, "batch_size": args.batch_size,
        "protocol": protocol, "seg_size": args.seg_size, "rounds": args.rounds, "eval_matrix": eval_matrix,
        "source_model": getattr(bench, "model_name", ""),
    }
    (out_dir / "meta.json").write_text(json.dumps({**meta, "orders": orders}, indent=2))

    pids = ([int(p) for p in args.perms.split(",") if p.strip() and int(p) < len(orders)]
            if args.perms else list(range(args.perm_start, end)))
    n_failed = 0
    for pid in pids:
        spec = bench.spec(pid, orders[pid])
        print(f"\n[order {pid}] {' -> '.join(spec.order)}", flush=True)
        for name in methods:
            f = out_dir / f"{slug(name)}__perm{pid:02d}.json"
            if f.exists() and not args.overwrite:
                print(f"  {name:<30s} (done, skipped)", flush=True)
                continue
            seed = args.order_seed + pid
            torch.manual_seed(seed)
            t0 = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            try:  # one failing method must not cost the other methods of this call
                method = build_method(name, spec, budget, swarm_cfg, optim_cfg, seed=seed)
                rec = run_stream(method, spec, device, eval_matrix=eval_matrix, max_batches=args.check_batches)
            except Exception:
                n_failed += 1
                print(f"  {name:<30s} FAILED:\n{traceback.format_exc()}", flush=True)
                method = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            rec.update(meta=meta, wall_sec=time.time() - t0,
                       gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0)
            f.write_text(json.dumps(rec))
            print(f"  {name:<30s} err={rec['online_err']:6.2f}%  BWT={rec['bwt']:+6.2f}%  "
                  f"lat={rec['latency_ms_mean']:7.2f}ms  cost={rec['cost_per_batch']:5.2f}  ({rec['wall_sec']:.0f}s)", flush=True)
            del method
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"\nSaved to {out_dir}. Next: python experiments/analyze_revision.py", flush=True)
    if n_failed:
        sys.exit(f"{n_failed} run(s) failed (Traceback above)")


if __name__ == "__main__":
    main()
