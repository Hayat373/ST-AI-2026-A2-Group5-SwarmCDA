"""Label-free continual test-time adaptation baselines.

All methods share one interface:
    adapt_batch(x) -> logits   predict the batch, then adapt on it (predict-then-adapt)
    infer(x)       -> logits   predict without adapting (used for the forgetting matrix)
and count their forward (`n_fwd`) and backward (`n_bwd`) passes.

Baselines (re-implemented from the papers / official code, same optimizer for all):
    Source-Only   no adaptation, BN running statistics of the source model
    BN-Adapt      test-batch BN statistics, no gradient step (Schneider et al., NeurIPS 2020)
    Tent          entropy minimisation on BN affine parameters (Wang et al., ICLR 2021)
    SHOT-IM       information maximisation: entropy - diversity (Liang et al., ICML 2020)
    EATA          reliable + non-redundant sample selection, entropy re-weighting and
                  Fisher anti-forgetting regulariser (Niu et al., ICML 2022)
    CoTTA         EMA teacher, augmentation-averaged pseudo-labels, stochastic restore
                  (Wang et al., CVPR 2022)
`steps` (Tent/SHOT-IM/EATA) and `n_aug` (CoTTA) are what `budget.py` changes to match
every method's compute to SwarmCDA's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    clone_model,
    configure_full_adaptation,
    configure_norm_adaptation,
    marginal_entropy,
    softmax_entropy,
    trainable_named_params,
)


@dataclass
class OptimConfig:
    """Adam with lr 1e-3 and batch 200 is the CIFAR setup of the official CoTTA code; used for all."""

    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.0


def make_adam(params: List[nn.Parameter], cfg: OptimConfig) -> torch.optim.Optimizer:
    return torch.optim.Adam(params, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)


class CTTAMethod:
    name = "Method"

    def __init__(self) -> None:
        self.n_fwd = 0
        self.n_bwd = 0

    def adapt_batch(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def extra_log(self) -> Dict[str, object]:
        return {}


class SourceOnly(CTTAMethod):
    name = "Source-Only"

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = clone_model(model).eval()

    @torch.no_grad()
    def adapt_batch(self, x: torch.Tensor) -> torch.Tensor:
        self.n_fwd += 1
        return self.model(x)

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class BNAdapt(CTTAMethod):
    name = "BN-Adapt"

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = configure_norm_adaptation(clone_model(model))

    @torch.no_grad()
    def adapt_batch(self, x: torch.Tensor) -> torch.Tensor:
        self.n_fwd += 1
        return self.model(x)

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _GradientNormMethod(CTTAMethod):
    """Base for methods that update the BN affine parameters by gradient descent."""

    def __init__(self, model: nn.Module, optim_cfg: OptimConfig, steps: int = 1) -> None:
        super().__init__()
        self.model = configure_norm_adaptation(clone_model(model))
        self.params = [p for _, p in trainable_named_params(self.model)]
        self.opt = make_adam(self.params, optim_cfg)
        self.steps = max(1, int(steps))

    def loss(self, logits: torch.Tensor) -> Optional[torch.Tensor]:  # pragma: no cover
        raise NotImplementedError

    def adapt_batch(self, x: torch.Tensor) -> torch.Tensor:
        pred = None
        for step in range(self.steps):
            logits = self.model(x)
            self.n_fwd += 1
            if step == 0:
                pred = logits.detach()
            loss = self.loss(logits)
            if loss is None:  # e.g. EATA filtered out every sample
                continue
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.n_bwd += 1
            self.opt.step()
        return pred

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class Tent(_GradientNormMethod):
    name = "Tent"

    def loss(self, logits: torch.Tensor) -> torch.Tensor:
        return softmax_entropy(logits).mean()


class SHOTIM(_GradientNormMethod):
    name = "SHOT-IM"

    def loss(self, logits: torch.Tensor) -> torch.Tensor:
        return softmax_entropy(logits).mean() - marginal_entropy(logits)


class EATA(_GradientNormMethod):
    name = "EATA"

    def __init__(
        self,
        model: nn.Module,
        optim_cfg: OptimConfig,
        num_classes: int,
        fisher_x: Optional[torch.Tensor],
        steps: int = 1,
        e_margin_ratio: float = 0.40,
        d_margin: float = 0.05,
        fisher_alpha: float = 1.0,
        fisher_batch: int = 100,
    ) -> None:
        super().__init__(model, optim_cfg, steps=steps)
        self.e_margin = e_margin_ratio * math.log(num_classes)
        self.d_margin = d_margin
        self.fisher_alpha = fisher_alpha
        self.current_probs: Optional[torch.Tensor] = None
        self.anchor = [p.detach().clone() for p in self.params]
        self.fisher = self._compute_fisher(fisher_x, fisher_batch) if fisher_x is not None else None
        self.n_selected = 0
        self.n_seen = 0

    def _compute_fisher(self, fisher_x: torch.Tensor, bs: int) -> List[torch.Tensor]:
        """Diagonal Fisher on unlabeled in-distribution samples with pseudo-labels (as in EATA)."""
        fisher = [torch.zeros_like(p) for p in self.params]
        n_batches = 0
        for start in range(0, fisher_x.shape[0], bs):
            xb = fisher_x[start : start + bs]
            logits = self.model(xb)
            loss = F.cross_entropy(logits, logits.argmax(dim=1))
            self.model.zero_grad(set_to_none=True)
            loss.backward()
            for f, p in zip(fisher, self.params):
                if p.grad is not None:
                    f += p.grad.detach() ** 2
            n_batches += 1
        self.model.zero_grad(set_to_none=True)
        return [f / max(1, n_batches) for f in fisher]

    def loss(self, logits: torch.Tensor) -> Optional[torch.Tensor]:
        ent = softmax_entropy(logits)
        self.n_seen += logits.shape[0]
        keep = ent < self.e_margin  # reliable samples
        if not keep.any():
            return None
        probs = F.softmax(logits[keep], dim=1)
        ent_k = ent[keep]
        if self.current_probs is not None:  # non-redundant samples
            cos = F.cosine_similarity(self.current_probs.unsqueeze(0), probs, dim=1)
            keep2 = cos.abs() < self.d_margin
            if not keep2.any():
                return None
            probs, ent_k = probs[keep2], ent_k[keep2]
        with torch.no_grad():
            mean_p = probs.mean(dim=0).detach()
            self.current_probs = mean_p if self.current_probs is None else 0.9 * self.current_probs + 0.1 * mean_p
        self.n_selected += int(ent_k.shape[0])
        coeff = 1.0 / torch.exp(ent_k.detach() - self.e_margin)
        loss = (ent_k * coeff).mean()
        if self.fisher is not None and self.fisher_alpha > 0:
            reg = sum((f * (p - a) ** 2).sum() for f, p, a in zip(self.fisher, self.params, self.anchor))
            loss = loss + self.fisher_alpha * reg
        return loss

    def extra_log(self) -> Dict[str, object]:
        # n_seen already counts every gradient step (loss() runs once per step), so no extra / steps
        return {"eata_selected_fraction": self.n_selected / max(1, self.n_seen), "eata_d_margin": self.d_margin}


def tta_augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """CoTTA-style augmentation of a whole batch (one random draw per call).

    Images (B,C,H,W) in [0,1]: random affine (rotation/translation/scale), horizontal flip,
    brightness/contrast jitter and small Gaussian noise. Feature vectors (B,D): Gaussian
    noise and feature dropout, the closest analogue for cached backbone features.
    """
    dev = x.device

    def u(lo: float, hi: float) -> float:
        return float(lo + (hi - lo) * torch.rand(1, generator=gen).item())

    if x.dim() == 4:
        b = x.shape[0]
        ang = math.radians(u(-15.0, 15.0))
        scale = u(0.9, 1.1)
        tx, ty = u(-1 / 16, 1 / 16), u(-1 / 16, 1 / 16)
        cos, sin = math.cos(ang) / scale, math.sin(ang) / scale
        theta = torch.tensor([[cos, -sin, tx], [sin, cos, ty]], device=dev, dtype=x.dtype).expand(b, 2, 3)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        out = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
        if u(0, 1) < 0.5:
            out = out.flip(dims=[3])
        mean = out.mean(dim=(1, 2, 3), keepdim=True)
        out = (out - mean) * u(0.8, 1.2) + mean * u(0.8, 1.2)
        out = out + 0.005 * torch.randn(out.shape, generator=gen, device="cpu").to(dev)
        return out.clamp(0.0, 1.0)
    noise = torch.randn(x.shape, generator=gen, device="cpu").to(dev) * 0.1 * x.std(dim=0, keepdim=True)
    mask = (torch.rand(x.shape, generator=gen, device="cpu") > 0.1).to(dev).to(x.dtype) / 0.9
    return (x + noise) * mask


class CoTTA(CTTAMethod):
    name = "CoTTA"

    def __init__(
        self,
        model: nn.Module,
        optim_cfg: OptimConfig,
        n_aug: int = 32,
        anchor_threshold: float = 0.92,
        ema: float = 0.999,
        restore_prob: float = 0.01,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.model = configure_full_adaptation(clone_model(model))
        self.source_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.teacher = clone_model(self.model)
        self.anchor = clone_model(self.model)
        for m in (self.teacher, self.anchor):
            m.requires_grad_(False)
        self.params = [p for _, p in trainable_named_params(self.model)]
        self.opt = make_adam(self.params, optim_cfg)
        self.n_aug = int(n_aug)
        self.ap = anchor_threshold
        self.ema = ema
        self.rst = restore_prob
        self.gen = torch.Generator().manual_seed(seed)
        self.n_aug_batches = 0
        self.n_batches = 0

    def adapt_batch(self, x: torch.Tensor) -> torch.Tensor:
        self.n_batches += 1
        logits = self.model(x)
        with torch.no_grad():
            anchor_prob = F.softmax(self.anchor(x), dim=1).max(dim=1)[0]
            t_logits = self.teacher(x)
            self.n_fwd += 3
            if self.n_aug > 0 and anchor_prob.mean() < self.ap:
                self.n_aug_batches += 1
                t_logits = torch.stack([self.teacher(tta_augment(x, self.gen)) for _ in range(self.n_aug)]).mean(0)
                self.n_fwd += self.n_aug
        loss = -(F.softmax(t_logits, dim=1) * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.n_bwd += 1
        self.opt.step()
        with torch.no_grad():
            for t_p, s_p in zip(self.teacher.parameters(), self.model.parameters()):
                t_p.mul_(self.ema).add_(s_p.detach(), alpha=1.0 - self.ema)
            if self.rst > 0:
                for name, p in self.model.named_parameters():
                    if p.requires_grad:
                        mask = (torch.rand(p.shape, generator=self.gen) < self.rst).to(p.device).to(p.dtype)
                        p.mul_(1.0 - mask).add_(self.source_state[name] * mask)
        return t_logits.detach()

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> torch.Tensor:
        return self.teacher(x)

    def extra_log(self) -> Dict[str, object]:
        return {"cotta_aug_batch_fraction": self.n_aug_batches / max(1, self.n_batches), "cotta_n_aug": self.n_aug}
