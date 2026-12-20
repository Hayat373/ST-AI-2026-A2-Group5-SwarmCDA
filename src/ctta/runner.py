"""Run one method over one continual domain order and compute the reported metrics.

Metrics (all in %):
  online_err      mean over target domains of the error of the predictions made on the
                  stream *before* adapting on each batch (predict-then-adapt).
  bwt             backward transfer on the held-out eval splits,
                  BWT = mean_{j<T} (R[T, j] - R[j, j]), R[t, j] = accuracy on domain j after
                  the stream has finished domain t. Negative BWT = forgetting.
  forgetting      max(0, -BWT): catastrophic forgetting rate.
  src_forgetting  accuracy lost on the clean source domain: R[0, src] - R[T, src].
  latency_ms      wall-clock time of adapt_batch per batch (CUDA-synchronised).
  cost_per_batch  measured forward-pass equivalents per batch: (n_fwd + 2 n_bwd) / n_batches.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, List

import numpy as np
import torch

from .benchmarks import StreamDomain, StreamSpec
from .common import BWD_COST, batches, sync
from .methods import BNAdapt, CoTTA, CTTAMethod, EATA, OptimConfig, SHOTIM, SourceOnly, Tent
from .swarm_online import SwarmCDAOnline, SwarmOnlineConfig

OURS = "SwarmCDA (Ours)"
MAIN_METHODS = ["Source-Only", "BN-Adapt", "Tent", "SHOT-IM", "EATA", "CoTTA", OURS]
ABLATIONS = {
    "Abl: Entropy-only fitness": dict(fitness="entropy"),
    "Abl: Static PSO (no re-div)": dict(rediversify=False),
    "Abl: Entropy-only + Static": dict(fitness="entropy", rediversify=False),
    "Abl: Fixed weights (no PSO)": dict(use_pso=False),
    "Abl: Random search (same E)": dict(search="random"),
}
# Diagnostic (not a deployable method): re-diversify at the true domain boundaries instead of the detector.
DIAGNOSTICS = {
    "Diag: Oracle re-div (true boundaries)": dict(oracle_rediv=True, rediversify=False),
}
# Design candidates, compared ONLY on the held-out validation corruptions (cifar10c_val / cifar100c_val).
_ANCHOR_FLOOR = dict(bounds=((0.0, 2.0), (0.0, 2.0), (0.5, 5.0)))
_FAST_DETECT = dict(shift_cooldown=3, shift_kappa=2.5, shift_warmup=3)
TUNE_VARIANTS = {
    "Tune: V0 current": dict(),
    "Tune: Fixed weights": dict(use_pso=False),
    "Tune: V1 anchor floor": dict(_ANCHOR_FLOOR),
    "Tune: V2 stability fitness": dict(fitness="ent_div_stab"),
    "Tune: V3 next-batch fitness": dict(prequential=True),
    "Tune: V4 fast shift detector": dict(_FAST_DETECT),
    "Tune: V5 = V1+V3+V4": dict(**_ANCHOR_FLOOR, prequential=True, **_FAST_DETECT),
    "Tune: V6 = V2+V3+V4": dict(fitness="ent_div_stab", prequential=True, **_FAST_DETECT),
}


@dataclass
class Budget:
    """`matched`: every adaptive method gets SwarmCDA's forward-pass equivalents per batch.
    `default`: the hyper-parameters published by each method (1 step, CoTTA with 32 augs)."""

    mode: str
    grad_steps: int
    cotta_aug: int
    units: float = 0.0  # SwarmCDA's forward-pass equivalents per batch (matched mode)


def make_budget(mode: str, swarm_cfg: SwarmOnlineConfig) -> Budget:
    if mode == "default":
        return Budget("default", 1, 32)
    units = 1 + swarm_cfg.evals_per_batch + 2 * BWD_COST  # SwarmCDA: (1+E) fwd + 2 bwd
    steps = max(1, int(round(units / (1 + BWD_COST))))  # Tent/SHOT-IM/EATA: 1 fwd + 1 bwd per step
    cotta_aug = max(0, int(round(units - 3 - BWD_COST)))  # CoTTA: 3 fwd + 1 bwd + n_aug fwd
    return Budget("matched", steps, cotta_aug, float(units))


def cotta_n_aug(budget: Budget, spec: StreamSpec) -> int:
    """CoTTA augments only the batches on which the frozen source (anchor) model is unsure, a fraction f
    of the batches. Its cost is therefore 5 + f * n_aug forward-pass equivalents; with
    n_aug = (units - 5) / f the *expected* cost equals SwarmCDA's budget. f depends only on the frozen
    source model and the data (measured in our first runs: 0.30 CIFAR-10-C, 0.60 CIFAR-100-C,
    about 0.75 Office-Home); spec.cotta_trigger = 1.0 keeps the uncalibrated value."""
    if budget.mode != "matched" or budget.units <= 0:
        return budget.cotta_aug
    f = min(1.0, max(0.05, float(getattr(spec, "cotta_trigger", 1.0))))
    return max(1, int(round((budget.units - 3 - BWD_COST) / f)))


def build_method(name: str, spec: StreamSpec, budget: Budget, swarm_cfg: SwarmOnlineConfig,
                 optim_cfg: OptimConfig, seed: int) -> CTTAMethod:
    m = spec.model
    if name == "Source-Only":
        return SourceOnly(m)
    if name == "BN-Adapt":
        return BNAdapt(m)
    if name == "Tent":
        return Tent(m, optim_cfg, steps=budget.grad_steps)
    if name == "SHOT-IM":
        return SHOTIM(m, optim_cfg, steps=budget.grad_steps)
    if name == "EATA":
        # EATA's redundancy margin epsilon: 0.05 is its ImageNet (1000-class) value; the EATA paper and
        # common CTTA benchmarks use 0.4 on CIFAR. With 0.05 on 10/65/100 classes almost every sample is
        # discarded as redundant and EATA barely adapts (0.2% of CIFAR-10-C samples in our first runs).
        d_margin = 0.05 if spec.num_classes >= 1000 else 0.4
        return EATA(m, optim_cfg, spec.num_classes, spec.fisher_x, steps=budget.grad_steps, d_margin=d_margin)
    if name == "CoTTA":
        return CoTTA(m, optim_cfg, n_aug=cotta_n_aug(budget, spec), anchor_threshold=spec.cotta_ap, seed=seed)
    if name == OURS:
        return SwarmCDAOnline(m, optim_cfg, swarm_cfg, seed=seed, name=OURS)
    if name in ABLATIONS:
        return SwarmCDAOnline(m, optim_cfg, replace(swarm_cfg, **ABLATIONS[name]), seed=seed, name=name)
    if name in DIAGNOSTICS:
        return SwarmCDAOnline(m, optim_cfg, replace(swarm_cfg, **DIAGNOSTICS[name]), seed=seed, name=name)
    if name in TUNE_VARIANTS:
        return SwarmCDAOnline(m, optim_cfg, replace(swarm_cfg, **TUNE_VARIANTS[name]), seed=seed, name=name)
    raise ValueError(f"unknown method {name}")


@torch.no_grad()
def _accuracy(method: CTTAMethod, dom: StreamDomain, prep: Callable, bs: int) -> float:
    n = dom.eval_y.shape[0]
    if n == 0:
        return float("nan")
    correct = 0
    for s, e in batches(n, bs):
        pred = method.infer(prep(dom.eval_x[s:e])).argmax(1).cpu()
        correct += int((pred == dom.eval_y[s:e]).sum())
    return 100.0 * correct / n


def run_stream(method: CTTAMethod, spec: StreamSpec, device: torch.device) -> Dict[str, object]:
    T = len(spec.targets)
    cols = [spec.source] + spec.targets          # column 0 = source, 1..T = targets in order
    R = np.full((T + 1, T + 1), np.nan)
    R[0, :] = [_accuracy(method, d, spec.prep, spec.batch_size) for d in cols]

    per_domain_err: List[float] = []
    lat: List[float] = []
    n_batches = 0
    boundaries: List[int] = []  # 1-based index of the first batch of every target domain
    for t, dom in enumerate(spec.targets, start=1):
        boundaries.append(n_batches + 1)
        if t > 1 and hasattr(method, "on_true_boundary"):
            method.on_true_boundary()  # only the oracle diagnostic acts on it
        wrong, total = 0, 0
        for s, e in batches(dom.stream_y.shape[0], spec.batch_size):
            if e - s < 2:  # BN needs >= 2 samples
                continue
            x = spec.prep(dom.stream_x[s:e])
            sync(device)
            t0 = time.perf_counter()
            logits = method.adapt_batch(x)
            sync(device)
            lat.append(1000.0 * (time.perf_counter() - t0))
            wrong += int((logits.argmax(1).cpu() != dom.stream_y[s:e]).sum())
            total += e - s
            n_batches += 1
        per_domain_err.append(100.0 * wrong / max(1, total))
        # diagonal + source column every step; the full last row at the end
        R[t, t] = _accuracy(method, dom, spec.prep, spec.batch_size)
        R[t, 0] = _accuracy(method, spec.source, spec.prep, spec.batch_size)
    for j in range(1, T):
        R[T, j] = _accuracy(method, cols[j], spec.prep, spec.batch_size)

    bwt = float(np.nanmean([R[T, j] - R[j, j] for j in range(1, T)])) if T > 1 else 0.0
    if not np.isfinite(bwt):  # no eval split
        bwt = float("nan")
    lat_arr = np.asarray(lat[1:] if len(lat) > 1 else lat)  # drop the first (warm-up) batch
    return {
        "method": method.name,
        "perm_id": spec.perm_id,
        "order": spec.order,
        "per_domain_err": per_domain_err,
        "online_err": float(np.mean(per_domain_err)),
        "bwt": bwt,
        "forgetting": float(max(0.0, -bwt)) if np.isfinite(bwt) else float("nan"),
        "src_forgetting": float(R[0, 0] - R[T, 0]),
        "acc_matrix": np.where(np.isnan(R), None, np.round(R, 3)).tolist(),
        "latency_ms_mean": float(lat_arr.mean()),
        "latency_ms_std": float(lat_arr.std(ddof=1)) if len(lat_arr) > 1 else 0.0,
        "latency_ms_median": float(np.median(lat_arr)),
        "latency_ms_q25": float(np.percentile(lat_arr, 25)),
        "latency_ms_q75": float(np.percentile(lat_arr, 75)),
        "n_batches": n_batches,
        "domain_start_batches": boundaries,
        "fwd_per_batch": method.n_fwd / max(1, n_batches),
        "bwd_per_batch": method.n_bwd / max(1, n_batches),
        "cost_per_batch": (method.n_fwd + BWD_COST * method.n_bwd) / max(1, n_batches),
        **method.extra_log(),
    }
