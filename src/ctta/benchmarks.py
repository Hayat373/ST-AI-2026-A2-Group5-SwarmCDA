"""Continual target streams for the CTTA protocol.

* cifar10c / cifar100c : the 15 corruptions at severity 5 (Hendrycks & Dietterich, ICLR 2019).
  Source models are the standard RobustBench ones used by Tent/CoTTA/EATA:
  WideResNet-28-10 ("Standard") for CIFAR-10 and ResNeXt-29 ("Hendrycks2020AugMix_ResNeXt")
  for CIFAR-100. The source domain is the clean CIFAR test set.
* office_home : cached frozen ResNet-50 features (experiments/extract_features.py). The first
  domain of every order is the labeled source; a BN-MLP head is trained on it.
* synthetic : the in-code shifted-feature stream (CPU smoke test).
* imagenetc : ImageNet-C (Hendrycks & Dietterich), 15 corruptions at severity 5, torchvision ResNet-50
  ("Standard_R50" in RobustBench); images are decoded lazily from the JPEG files.

Protocols (CIFAR-C; `protocol=`):
  paper      severity 5, 1,000 held-out images per corruption for the accuracy matrix (BWT) and n_stream
             streamed images (2,000 in the paper's first tables)
  full       severity 5, all 10,000 images per corruption streamed (the standard CTTA stream; no BWT)
  gradual    severity 1-2-3-4-5-4-3-2-1 within every corruption (gradual shift, as in CoTTA), `seg_size`
             images per severity segment, all segments disjoint images
  recurring  the 15-corruption sequence visited `rounds` times, `seg_size` new images per visit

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
    kind: str = "cifar"                   # "cifar" | "imagenet" | "imagenet_vit" | "features": published optimizers
    protocol: str = "paper"
    rounds: int = 1                       # recurring protocol: number of visits of the corruption sequence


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
        protocol: str = "paper",
        seg_size: int = 1000,
        rounds: int = 10,
    ) -> None:
        self.dataset = dataset
        self.protocol, self.seg_size, self.rounds = protocol, seg_size, rounds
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
        self.blocks: Dict[str, List[StreamDomain]] = {}  # gradual / recurring: segments of each corruption
        empty_x = torch.zeros((0, 32, 32, 3), dtype=torch.uint8)
        empty_y = torch.zeros((0,), dtype=torch.long)
        for k, name in enumerate(self.corruptions):
            arr = np.load(c_dir / f"{name}.npy", mmap_mode="r")
            if protocol in ("paper", "full"):
                x, y = arr[lo:hi], labels[lo:hi]
                st, ev = _split(len(y), n_eval if protocol == "paper" else 0,
                                n_stream if protocol == "paper" else 0, split_seed + k)
                self.domains[name] = StreamDomain(
                    name, torch.from_numpy(np.ascontiguousarray(x[st])), torch.from_numpy(y[st]).long(),
                    torch.from_numpy(np.ascontiguousarray(x[ev])), torch.from_numpy(y[ev]).long(),
                )
                continue
            idx = np.random.default_rng(split_seed + k).permutation(10000)
            if protocol == "gradual":
                plan = [(sev, j) for j, sev in enumerate([1, 2, 3, 4, 5, 4, 3, 2, 1])]
            elif protocol == "recurring":
                plan = [(severity, j) for j in range(rounds)]
            else:
                raise ValueError(f"unknown protocol {protocol}")
            assert len(plan) * seg_size <= 10000, "segments must use disjoint images"
            segs = []
            for sev, j in plan:
                ii = np.sort(idx[j * seg_size:(j + 1) * seg_size])
                off = (sev - 1) * 10000
                segs.append(StreamDomain(f"{name}@s{sev}#{j}", torch.from_numpy(np.ascontiguousarray(arr[off + ii])),
                                         torch.from_numpy(labels[off + ii]).long(), empty_x, empty_y))
            self.blocks[name] = segs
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
        if self.protocol == "gradual":
            targets = [d for n in order for d in self.blocks[n]]
        elif self.protocol == "recurring":
            targets = [self.blocks[n][r] for r in range(self.rounds) for n in order]
        else:
            targets = [self.domains[n] for n in order]
        return StreamSpec(
            perm_id=perm_id, order=[d.name for d in targets] if self.protocol in ("gradual", "recurring") else order,
            model=self.model, source=self.source, protocol=self.protocol, rounds=self.rounds,
            targets=targets, num_classes=self.num_classes,
            batch_size=self.batch_size, prep=self.prep, fisher_x=self.prep(self.fisher_raw),
            cotta_ap=0.92 if self.is10 else 0.72,
            # measured on the 15 test corruptions in the first runs (constant over orders); the
            # validation corruptions keep the uncalibrated budget (CoTTA is not run on them)
            cotta_trigger=1.0 if self.dataset.endswith("_val") else (0.30 if self.is10 else 0.60),
        )


# --------------------------------------------------------------------------------------
# ImageNet-C (lazy JPEG decoding)
# --------------------------------------------------------------------------------------
class LazyJPEG:
    """Read-only image array over JPEG files: x[s:e] decodes the files to a uint8 (n, 224, 224, 3) tensor.
    The next slice of the same length is decoded in the background (prefetch); decoding is not inside the
    timed adaptation step of the runner."""

    def __init__(self, paths: Sequence[str], threads: int = 6) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.paths = list(paths)
        self.shape = (len(self.paths), 224, 224, 3)
        self.pool = ThreadPoolExecutor(max_workers=threads) if self.paths else None   # decodes files
        self.outer = ThreadPoolExecutor(max_workers=1) if self.paths else None         # one slice at a time
        self._next: Optional[Tuple[Tuple[int, int], object]] = None

    def __len__(self) -> int:
        return len(self.paths)

    @staticmethod
    def _load(path: str) -> np.ndarray:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("RGB")
            if im.size != (224, 224):  # ImageNet-C files are 224x224 already; be safe otherwise
                w, h = im.size
                r = 256 / min(w, h)
                im = im.resize((max(224, round(w * r)), max(224, round(h * r))), Image.BILINEAR)
                w, h = im.size
                l, t = (w - 224) // 2, (h - 224) // 2
                im = im.crop((l, t, l + 224, t + 224))
            return np.asarray(im, dtype=np.uint8)

    def _decode(self, s: int, e: int):
        return self.outer.submit(lambda: np.stack(list(self.pool.map(self._load, self.paths[s:e]))) if e > s
                                 else np.zeros((0, 224, 224, 3), np.uint8))

    def __getitem__(self, sl: slice) -> torch.Tensor:
        s, e, _ = sl.indices(len(self.paths))
        if e <= s:
            return torch.zeros((0, 224, 224, 3), dtype=torch.uint8)
        if self._next is not None and self._next[0] == (s, e):
            fut = self._next[1]
        else:
            fut = self._decode(s, e)
        n = e - s
        if e < len(self.paths):
            self._next = ((e, min(len(self.paths), e + n)), self._decode(e, min(len(self.paths), e + n)))
        else:
            self._next = None
        return torch.from_numpy(fut.result())


def find_imagenetc_root(root: str) -> Optional[Path]:
    """Folder that holds <corruption>/5/<wnid>/*.JPEG for the 15 corruptions (any nesting below `root`)."""
    for p in sorted(Path(root).rglob("gaussian_noise")):
        if (p / "5").is_dir():
            return p.parent
    return None


class ImageNetCBenchmark:
    """ImageNet-C, severity 5, the first `n_stream` images (by file name) of every corruption, streamed in
    batches of 64 (the CoTTA / RobustBench protocol uses 5,000 images per corruption). No held-out split:
    online error only. Source model: torchvision ResNet-50 (IMAGENET1K_V1) via RobustBench "Standard_R50", or
    with arch="vit_b16" a ViT-B/16 (timm `vit_base_patch16_224.augreg_in21k_ft_in1k`, the backbone of SAR, RMT
    and ViDA; torchvision `vit_b_16` IMAGENET1K_V1 if timm is missing)."""

    def __init__(self, data_root: str, device: torch.device, n_stream: int = 5000, batch_size: int = 64,
                 model_dir: str = "", arch: str = "resnet50") -> None:
        self.device, self.batch_size, self.num_classes, self.arch = device, batch_size, 1000, arch
        self.corruptions = list(CORRUPTIONS)
        root = find_imagenetc_root(data_root)
        if root is None:
            raise FileNotFoundError(f"ImageNet-C (<corruption>/5/<wnid>/*.JPEG) not found below {data_root}.")
        wnids = sorted(d.name for d in (root / "gaussian_noise" / "5").iterdir() if d.is_dir())
        if len(wnids) != 1000:
            raise RuntimeError(f"expected 1000 class folders in {root / 'gaussian_noise' / '5'}, found {len(wnids)}")
        cls = {w: i for i, w in enumerate(wnids)}
        self.domains: Dict[str, StreamDomain] = {}
        empty_y = torch.zeros((0,), dtype=torch.long)
        for name in self.corruptions:
            files = sorted((root / name / "5").glob("*/*.JPEG"), key=lambda f: f.name)
            if n_stream > 0:
                files = files[:n_stream]
            if not files:
                raise FileNotFoundError(f"no images for {name} in {root / name / '5'}")
            y = torch.tensor([cls[f.parent.name] for f in files], dtype=torch.long)
            self.domains[name] = StreamDomain(name, LazyJPEG([str(f) for f in files]), y, LazyJPEG([]), empty_y)
        self.source = StreamDomain("clean", LazyJPEG([]), empty_y, LazyJPEG([]), empty_y)
        if arch == "vit_b16":
            self.model, self.model_name = load_vit_b16(model_dir)
            self.model = self.model.to(device).eval()
            return
        try:
            from robustbench.utils import load_model
        except ImportError as e:  # pragma: no cover
            raise ImportError("ImageNet-C needs RobustBench: pip install git+https://github.com/RobustBench/robustbench.git") from e
        md = model_dir or str(Path(data_root) / "models")
        os.makedirs(os.path.join(md, "imagenet", "corruptions"), exist_ok=True)
        self.model = load_model(model_name="Standard_R50", dataset="imagenet", threat_model="corruptions",
                                model_dir=md).to(device).eval()

    def prep(self, xb: torch.Tensor) -> torch.Tensor:
        return xb.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)

    def orders(self, n_perms: int, seed: int) -> List[List[str]]:
        return domain_orders(self.corruptions, n_perms, seed, fix_first=False)

    def spec(self, perm_id: int, order: List[str]) -> StreamSpec:
        # EATA's Fisher needs clean ImageNet validation images, which are not used here: EATA runs without
        # the Fisher regulariser on ImageNet-C (i.e. as ETA). CoTTA uses its ImageNet threshold 0.1.
        return StreamSpec(
            perm_id=perm_id, order=order, model=self.model, source=self.source,
            targets=[self.domains[n] for n in order], num_classes=1000, batch_size=self.batch_size,
            prep=self.prep, fisher_x=None, cotta_ap=0.1, cotta_trigger=1.0,
            kind="imagenet_vit" if self.arch == "vit_b16" else "imagenet", protocol="full",
        )


class Normalized(nn.Module):
    """Input normalisation in front of a classifier that expects normalised images (inputs in [0, 1])."""

    def __init__(self, model: nn.Module, mean, std) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model((x - self.mean) / self.std)


def load_vit_b16(model_dir: str = "") -> Tuple[nn.Module, str]:
    """ViT-B/16 ImageNet classifier for 224x224 inputs in [0, 1]. timm (fused attention, smaller memory) is
    preferred; torchvision is the fallback. Set SWARMCDA_VIT_RANDOM=1 to skip the weight download (tests only)."""
    random_init = os.environ.get("SWARMCDA_VIT_RANDOM") == "1"
    if model_dir:
        os.environ.setdefault("TORCH_HOME", os.path.join(model_dir, "torch"))
        os.environ.setdefault("HF_HOME", os.path.join(model_dir, "hf"))
    try:
        import timm
        name = "vit_base_patch16_224.augreg_in21k_ft_in1k"
        net = timm.create_model(name, pretrained=not random_init)
        cfg = getattr(net, "pretrained_cfg", {}) or {}
        mean, std = cfg.get("mean", (0.5, 0.5, 0.5)), cfg.get("std", (0.5, 0.5, 0.5))
        return Normalized(net, mean, std), "timm/" + name
    except ImportError:
        import torchvision
        weights = None if random_init else torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1
        net = torchvision.models.vit_b_16(weights=weights)
        return Normalized(net, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), "torchvision/vit_b_16"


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
            cotta_ap=self.cotta_ap, cotta_trigger=self.cotta_trigger, kind="features",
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
                    n_eval: int = 1000, n_stream: int = 0, batch_size: int = 0, model_dir: str = "",
                    protocol: str = "paper", seg_size: int = 1000, rounds: int = 10):
    if name in ("cifar10c", "cifar100c", "cifar10c_val", "cifar100c_val"):
        return CifarCBenchmark(name, data_root, device, n_eval=n_eval, n_stream=n_stream,
                               batch_size=batch_size or 200, model_dir=model_dir,
                               corruptions=VAL_CORRUPTIONS if name.endswith("_val") else None,
                               protocol=protocol, seg_size=seg_size, rounds=rounds)
    if name in ("imagenetc", "imagenetc_vit"):
        return ImageNetCBenchmark(data_root, device, n_stream=n_stream or 5000, batch_size=batch_size or 64,
                                  model_dir=model_dir, arch="vit_b16" if name == "imagenetc_vit" else "resnet50")
    if name == "office_home":
        raw, k = load_office_home_features(cache_dir)
        # CoTTA trigger share measured in the first runs: 0.60-1.00 depending on the source domain, mean 0.75
        return FeatureBenchmark(raw, k, device, batch_size=batch_size or 64, cotta_ap=0.5, cotta_trigger=0.75)
    if name == "synthetic":
        raw, k = synthetic_features()
        return FeatureBenchmark(raw, k, device, batch_size=batch_size or 64, fixed_source="D0_Source", cotta_ap=0.9)
    raise ValueError(f"unknown benchmark {name}")
