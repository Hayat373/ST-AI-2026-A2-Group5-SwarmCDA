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
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ctta.benchmarks import build_benchmark
from src.ctta.methods import OptimConfig
from src.ctta.runner import ABLATIONS, DIAGNOSTICS, MAIN_METHODS, TUNE_VARIANTS, build_method, make_budget, run_stream
from src.ctta.swarm_online import SwarmOnlineConfig


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=["cifar10c", "cifar100c", "office_home", "synthetic", "cifar10c_val", "cifar100c_val"])
    ap.add_argument("--data-root", default="data", help="Folder holding CIFAR-10-C/ or CIFAR-100-C/ (CIFAR only).")
    ap.add_argument("--cache-dir", default="data/cache/office_home", help="Cached features (Office-Home only).")
    ap.add_argument("--model-dir", default="", help="Where RobustBench stores checkpoints (default <data-root>/models).")
    ap.add_argument("--n-perms", type=int, default=10, help="Number of domain orders (>= 10 for the paper).")
    ap.add_argument("--perm-start", type=int, default=0)
    ap.add_argument("--perm-end", type=int, default=-1, help="Exclusive; -1 = n-perms.")
    ap.add_argument("--perms", default="", help="Comma-separated order ids to run (overrides --perm-start/--perm-end).")
    ap.add_argument("--order-seed", type=int, default=2026)
    ap.add_argument("--budget", default="matched", choices=["matched", "default"])
    ap.add_argument("--suite", default="all", choices=["main", "ablation", "all", "tune"])
    ap.add_argument("--methods", default="", help="Comma-separated subset of method names (overrides --suite).")
    ap.add_argument("--n-eval", type=int, default=1000, help="Held-out images per corruption for BWT (CIFAR).")
    ap.add_argument("--n-stream", type=int, default=0, help="Stream images per corruption (0 = all remaining).")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = 200 (CIFAR) / 64 (features).")
    ap.add_argument("--particles", type=int, default=8)
    ap.add_argument("--evals-per-batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "results" / "ctta" / args.benchmark / args.budget
    out_dir.mkdir(parents=True, exist_ok=True)

    swarm_cfg = SwarmOnlineConfig(num_particles=args.particles, evals_per_batch=args.evals_per_batch)
    optim_cfg = OptimConfig(lr=args.lr)
    budget = make_budget(args.budget, swarm_cfg)
    if args.methods:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        methods = (MAIN_METHODS if args.suite in ("main", "all") else []) + (
            list(ABLATIONS) if args.suite in ("ablation", "all") else []) + (
            list(TUNE_VARIANTS) if args.suite == "tune" else [])

    print(f"device={device} budget={budget} methods={methods}", flush=True)
    bench = build_benchmark(args.benchmark, device, data_root=args.data_root, cache_dir=args.cache_dir,
                            n_eval=args.n_eval, n_stream=args.n_stream, batch_size=args.batch_size,
                            model_dir=args.model_dir)
    orders = bench.orders(args.n_perms, args.order_seed)
    if len(orders) < args.n_perms:
        print(f"NOTE: only {len(orders)} distinct orders exist for {args.benchmark}.", flush=True)
    end = len(orders) if args.perm_end < 0 else min(args.perm_end, len(orders))

    meta = {
        "benchmark": args.benchmark, "budget": asdict(budget), "swarm_config": asdict(swarm_cfg),
        "optim_config": asdict(optim_cfg), "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or platform.machine(),
        "torch": torch.__version__, "python": platform.python_version(),
        "n_stream": args.n_stream, "n_eval": args.n_eval, "batch_size": args.batch_size,
    }
    (out_dir / "meta.json").write_text(json.dumps({**meta, "orders": orders}, indent=2))

    pids = ([int(p) for p in args.perms.split(",") if p.strip() and int(p) < len(orders)]
            if args.perms else list(range(args.perm_start, end)))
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
            method = build_method(name, spec, budget, swarm_cfg, optim_cfg, seed=seed)
            t0 = time.time()
            rec = run_stream(method, spec, device)
            rec.update(meta=meta, wall_sec=time.time() - t0)
            f.write_text(json.dumps(rec))
            print(f"  {name:<30s} err={rec['online_err']:6.2f}%  BWT={rec['bwt']:+6.2f}%  "
                  f"lat={rec['latency_ms_mean']:7.2f}ms  cost={rec['cost_per_batch']:5.2f}  ({rec['wall_sec']:.0f}s)", flush=True)
            del method
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"\nSaved to {out_dir}. Next: python experiments/analyze_ctta.py --benchmarks {args.benchmark} --budget {args.budget}", flush=True)


if __name__ == "__main__":
    main()
