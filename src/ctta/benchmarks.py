"""Continual target streams for the CTTA protocol.

* cifar10c / cifar100c : the 15 corruptions at severity 5 (Hendrycks & Dietterich, ICLR 2019).
  Source models are the standard RobustBench ones used by Tent/CoTTA/EATA:
  WideResNet-28-10 ("Standard") for CIFAR-10 and ResNeXt-29 ("Hendrycks2020AugMix_ResNeXt")
  for CIFAR-100. The source domain is the clean CIFAR test set.
* office_home : cached frozen ResNet-50 features (experiments/extract_features.py). The first
  domain of every order is the labeled source; a BN-MLP head is trained on it.
* synthetic : the in-code shifted-feature stream (CPU smoke test).

Every domain is split once (fixed seed) into a *stream* part, which the method adapts on,
and a held-out *eval* part, used only to fill the accuracy matrix R[t, j] for backward
transfer. A domain order (permutation) only changes the order in which domains arrive.
"""

from __future__ import annotations

import itertools
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog",
    "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
# The four extra CIFAR-C corruptions (Hendrycks & Dietterich) are disjoint from the 15 test corruptions;
# they serve as a held-out *validation* stream for choosing SwarmCDA's design (never the test results).
VAL_CORRUPTIONS = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]


@dataclass
class StreamDomain:
    name: str
    stream_x: torch.Tensor
    stream_y: torch.Tensor
    eval_x: torch.Tensor
    eval_y: torch.Tensor


@dataclass
class StreamSpec:
    perm_id: int
    order: List[str]
    model: nn.Module                      # source model, eval mode, on device
    source: StreamDomain                  # only eval_x/eval_y (+ fisher_x) are used
    targets: List[StreamDomain]
    num_classes: int
    batch_size: int
    prep: Callable[[torch.Tensor], torch.Tensor]  # raw stored batch -> model input on device
    fisher_x: Optional[torch.Tensor]      # unlabeled in-distribution samples for EATA's Fisher
    cotta_ap: float
    cotta_trigger: float = 1.0            # expected share of batches on which CoTTA augments (budget matching)


def domain_orders(names: Sequence[str], n_perms: int, seed: int, fix_first: bool) -> List[List[str]]:
    """Order 0 is the canonical order; the rest are distinct seeded random permutations."""
    names = list(names)
    rng = np.random.default_rng(seed)
    head, tail = (names[:1], names[1:]) if fix_first else ([], names)
    total = int(np.prod(range(1, len(tail) + 1)))
    orders = [names]
    seen = {tuple(names)}
    if total <= 5000:
        pool = [head + list(p) for p in itertools.permutations(tail)]
        rng.shuffle(pool)
        for o in pool:
            if len(orders) >= n_perms:
                break
            if tuple(o) not in seen:
                orders.append(o)
                seen.add(tuple(o))
    else:
        while len(orders) < n_perms:
            o = head + list(rng.permutation(tail))
            if tuple(o) not in seen:
                orders.append(o)
                seen.add(tuple(o))
    return orders[:n_perms]


def _split(n: int, n_eval: int, n_stream: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.random.default_rng(seed).permutation(n)
    n_eval = min(n_eval, n // 5) if n_eval > 0 else 0
    ev, rest = idx[:n_eval], idx[n_eval:]
    if n_stream > 0:
        rest = rest[:n_stream]
    return rest, ev


# --------------------------------------------------------------------------------------
# CIFAR-10-C / CIFAR-100-C
# --------------------------------------------------------------------------------------
class CifarCBenchmark:
    def __init__(
        self,
        dataset: str,
        data_root: str,
        device: torch.device,
        n_eval: int = 1000,
        n_stream: int = 0,
        severity: int = 5,
        batch_size: int = 200,
        split_seed: int = 0,
        model_dir: str = "",
        corruptions: Optional[Sequence[str]] = None,
    ) -> None:
        self.dataset = dataset
        self.corruptions = list(corruptions or CORRUPTIONS)
        self.is10 = dataset.startswith("cifar10c")
        self.device = device
        self.batch_size = batch_size
        self.num_classes = 10 if self.is10 else 100
        root = Path(data_root)
        c_dir = root / ("CIFAR-10-C" if self.is10 else "CIFAR-100-C")
        if not c_dir.exists():
            raise FileNotFoundError(
                f"{c_dir} not found. Download and extract it first (see README, 'CTTA benchmark')."
            )
        labels = np.load(c_dir / "labels.npy")
        lo, hi = (severity - 1) * 10000, severity * 10000
        self.domains: Dict[str, StreamDomain] = {}
        for k, name in enumerate(self.corruptions):
            x = np.load(c_dir / f"{name}.npy", mmap_mode="r")[lo:hi]
            y = labels[lo:hi]
            st, ev = _split(len(y), n_eval, n_stream, split_seed + k)
            self.domains[name] = StreamDomain(
                name, torch.from_numpy(np.ascontiguousarray(x[st])), torch.from_numpy(y[st]).long(),
                torch.from_numpy(np.ascontiguousarray(x[ev])), torch.from_numpy(y[ev]).long(),
            )
        self.source = self._clean_source(root, n_eval, split_seed)
        self.model = self._load_model(model_dir or str(root / "models"))

    def _clean_source(self, root: Path, n_eval: int, seed: int) -> StreamDomain:
        from torchvision import datasets

        cls = datasets.CIFAR10 if self.is10 else datasets.CIFAR100
        ds = cls(root=str(root), train=False, download=True)
        x = torch.from_numpy(np.asarray(ds.data))
        y = torch.tensor(ds.targets).long()
        idx = np.random.default_rng(seed + 999).permutation(len(y))
        ev, fi = idx[: max(n_eval, 1000)], idx[max(n_eval, 1000) : max(n_eval, 1000) + 2000]
        self.fisher_raw = x[fi]
        return StreamDomain("clean", x[:0], y[:0], x[ev], y[ev])

    def _load_model(self, model_dir: str) -> nn.Module:
        try:
            from robustbench.utils import load_model
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "CIFAR-C needs RobustBench for the standard source models:\n"
                "  pip install git+https://github.com/RobustBench/robustbench.git"
            ) from e
        name = "Standard" if self.is10 else "Hendrycks2020AugMix_ResNeXt"
        ds = "cifar10" if self.is10 else "cifar100"
        os.makedirs(os.path.join(model_dir, ds, "corruptions"), exist_ok=True)  # parallel runs: avoid makedirs race
        return load_model(model_name=name, dataset=ds, threat_model="corruptions", model_dir=model_dir).to(self.device).eval()

    def prep(self, xb: torch.Tensor) -> torch.Tensor:
        return xb.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)

    def orders(self, n_perms: int, seed: int) -> List[List[str]]:
        return domain_orders(self.corruptions, n_perms, seed, fix_first=False)

    def spec(self, perm_id: int, order: List[str]) -> StreamSpec:
        return StreamSpec(
            perm_id=perm_id, order=order, model=self.model, source=self.source,
            targets=[self.domains[n] for n in order], num_classes=self.num_classes,
            batch_size=self.batch_size, prep=self.prep, fisher_x=self.prep(self.fisher_raw),
            cotta_ap=0.92 if self.is10 else 0.72,
            # measured on the 15 test corruptions in the first runs (constant over orders); the
            # validation corruptions keep the uncalibrated budget (CoTTA is not run on them)
            cotta_trigger=1.0 if self.dataset.endswith("_val") else (0.30 if self.is10 else 0.60),
        )


# --------------------------------------------------------------------------------------
# Feature benchmarks (Office-Home cached ResNet-50 features, synthetic stream)
# --------------------------------------------------------------------------------------
class BNMLPHead(nn.Module):
    """Source classifier on frozen backbone features; BN layers make Tent/EATA/... applicable."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_head(x: torch.Tensor, y: torch.Tensor, num_classes: int, device: torch.device, seed: int,
               epochs: int = 30, bs: int = 64) -> nn.Module:
    torch.manual_seed(seed)
    model = BNMLPHead(x.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(x.shape[0], generator=g)
        for s in range(0, x.shape[0], bs):
            idx = perm[s : s + bs]
            if idx.numel() < 2:
                continue
            xb, yb = x[idx].to(device), y[idx].to(device)
            # light feature noise keeps the head from over-trusting source statistics
            loss = F.cross_entropy(model(xb + 0.05 * torch.randn_like(xb)), yb, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


class FeatureBenchmark:
    """Domains given as raw (x, y) feature tensors; the first domain of an order is the source."""

    def __init__(self, raw: Dict[str, Tuple[torch.Tensor, torch.Tensor]], num_classes: int,
                 device: torch.device, batch_size: int = 64, eval_frac: float = 0.2,
                 split_seed: int = 0, fixed_source: Optional[str] = None, cotta_ap: float = 0.9,
                 cotta_trigger: float = 1.0) -> None:
        self.raw, self.num_classes, self.device = raw, num_classes, device
        self.batch_size, self.eval_frac, self.split_seed = batch_size, eval_frac, split_seed
        self.fixed_source, self.cotta_ap, self.cotta_trigger = fixed_source, cotta_ap, cotta_trigger
        self.names = list(raw.keys())
        self._models: Dict[Tuple[str, int], nn.Module] = {}
        self.n_distinct = 0  # number of distinct domain orders (set by orders())

    def orders(self, n_perms: int, seed: int) -> List[List[str]]:
        """All distinct orders come first (the first ones are identical for any n_perms). With only
        4 Office-Home domains there are 24 distinct orders; runs beyond that repeat the orders with a
        new data split and a newly trained source head (repetition r = perm_id // n_distinct)."""
        tail = len(self.names) - (1 if self.fixed_source else 0)
        total = math.factorial(tail)
        if self.fixed_source:
            rest = [n for n in self.names if n != self.fixed_source]
            base = domain_orders([self.fixed_source] + rest, total, seed, fix_first=True)
        else:
            base = domain_orders(self.names, total, seed, fix_first=False)
        self.n_distinct = len(base)
        return [base[i % len(base)] for i in range(max(n_perms, len(base)))][:n_perms]

    def _rep(self, perm_id: int) -> int:
        return perm_id // self.n_distinct if self.n_distinct else 0

    def _split_domain(self, name: str, k: int, mean: torch.Tensor, std: torch.Tensor, rep: int = 0) -> StreamDomain:
        x, y = self.raw[name]
        x = (x - mean) / std
        n_eval = int(round(self.eval_frac * len(y)))
        st, ev = _split(len(y), n_eval, 0, self.split_seed + 1000 * rep + k)
        return StreamDomain(name, x[st], y[st], x[ev], y[ev])

    def spec(self, perm_id: int, order: List[str]) -> StreamSpec:
        src = order[0]
        rep = self._rep(perm_id)
        xs = self.raw[src][0]
        mean, std = xs.mean(0, keepdim=True), xs.std(0, keepdim=True).clamp_min(1e-5)
        doms = {n: self._split_domain(n, self.names.index(n), mean, std, rep) for n in order}
        if (src, rep) not in self._models:
            s = doms[src]
            self._models[(src, rep)] = train_head(s.stream_x, s.stream_y, self.num_classes, self.device,
                                                  seed=self.split_seed + 1000 * rep + 7)
        dev = self.device
        return StreamSpec(
            perm_id=perm_id, order=order[1:], model=self._models[(src, rep)], source=doms[src],
            targets=[doms[n] for n in order[1:]], num_classes=self.num_classes,
            batch_size=self.batch_size, prep=lambda xb: xb.to(dev), fisher_x=doms[src].stream_x[:2000].to(dev),
            cotta_ap=self.cotta_ap, cotta_trigger=self.cotta_trigger,
        )


def load_office_home_features(cache_dir: str) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], int]:
    from ..datasets import OFFICE_HOME_DOMAINS

    raw, k = {}, 0
    for dom in OFFICE_HOME_DOMAINS:
        f = Path(cache_dir) / f"{dom.replace(' ', '_')}.pt"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run experiments/extract_features.py first.")
        blob = torch.load(f, map_location="cpu")
        raw[dom] = (blob["features"].float(), blob["labels"].long())
        k = max(k, len(blob.get("classes", [])), int(blob["labels"].max()) + 1)
    return raw, k


def synthetic_features(seed: int = 0) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], int]:
    from ..datasets import build_synthetic_visual_stream

    stream, k = build_synthetic_visual_stream(seed=seed, samples_per_domain=1200)
    raw = {}
    for d in stream:
        raw[d.name] = (torch.cat([d.train_x, d.val_x, d.test_x]), torch.cat([d.train_y, d.val_y, d.test_y]))
    return raw, k


def build_benchmark(name: str, device: torch.device, data_root: str = "", cache_dir: str = "",
                    n_eval: int = 1000, n_stream: int = 0, batch_size: int = 0, model_dir: str = ""):
    if name in ("cifar10c", "cifar100c", "cifar10c_val", "cifar100c_val"):
        return CifarCBenchmark(name, data_root, device, n_eval=n_eval, n_stream=n_stream,
                               batch_size=batch_size or 200, model_dir=model_dir,
                               corruptions=VAL_CORRUPTIONS if name.endswith("_val") else None)
    if name == "office_home":
        raw, k = load_office_home_features(cache_dir)
        # CoTTA trigger share measured in the first runs: 0.60-1.00 depending on the source domain, mean 0.75
        return FeatureBenchmark(raw, k, device, batch_size=batch_size or 64, cotta_ap=0.5, cotta_trigger=0.75)
    if name == "synthetic":
        raw, k = synthetic_features()
        return FeatureBenchmark(raw, k, device, batch_size=batch_size or 64, fixed_source="D0_Source", cotta_ap=0.9)
    raise ValueError(f"unknown benchmark {name}")
