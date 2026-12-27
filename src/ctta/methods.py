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
    SAR           reliable entropy minimisation with sharpness-aware (SAM) updates and model
                  recovery (Niu et al., ICLR 2023)
    RoTTA         robust batch normalisation, category-balanced memory bank with timeliness and
                  uncertainty, teacher-student update on the memory (Yuan et al., CVPR 2023)
`steps` (Tent/SHOT-IM/EATA) and `n_aug` (CoTTA) are what `runner.make_budget` changes to match
every method's compute to SwarmCDA's ("matched" budget); the "published" budget uses each method's
own published setting (one step, its own optimizer, CoTTA with 32 augmentations).
Forward/backward passes are counted in units of one pass over the incoming batch, so a pass over a
memory of m samples counts m / B (RoTTA).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    clone_model,
    configure_full_adaptation,
    configure_norm_adaptation,
    is_norm_layer,
    marginal_entropy,
    softmax_entropy,
    trainable_named_params,
)


@dataclass
class OptimConfig:
    """Adam with lr 1e-3 and batch 200 is the CIFAR setup of the official CoTTA code (matched budget, all
    methods). The published budget sets `method="sgd"` where a method was published with SGD (EATA; Tent,
    SAR and CoTTA on ImageNet)."""

    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.0
    method: str = "adam"  # "adam" | "sgd"
    momentum: float = 0.9  # SGD only


def make_adam(params: List[nn.Parameter], cfg: OptimConfig) -> torch.optim.Optimizer:
    """Optimizer of `cfg` (the name is kept from the matched-budget code, where every method used Adam)."""
    if cfg.method == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    if cfg.method != "adam":
        raise ValueError(f"unknown optimizer {cfg.method}")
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
        return {"eata_selected_fraction": self.n_selected / max(1, self.n_seen), "eata_d_margin": self.d_margin,
                "optimizer": self.opt.__class__.__name__, "fisher": self.fisher is not None}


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


# --------------------------------------------------------------------------------------
# SAR (Niu et al., ICLR 2023)
# --------------------------------------------------------------------------------------
def sar_frozen(name: str) -> bool:
    """Norm parameters the official SAR code does not adapt: `layer4` of a ResNet; the last three blocks and
    the final norm of a ViT-B (timm names `blocks.9-11.`, `norm.`; torchvision `encoder_layer_9-11.`, `encoder.ln.`)."""
    vit = any(f"blocks.{i}." in name or f"encoder_layer_{i}." in name for i in (9, 10, 11))
    return "layer4" in name or vit or name.split(".")[-2:-1] == ["norm"] or "encoder.ln." in name


class SAR(CTTAMethod):
    """Sharpness-aware and reliable entropy minimisation, re-implemented from the official code.

    Per batch: entropy filter E < E0 = 0.4 ln K, SAM step (rho = 0.05) on the filtered entropy, second
    filter on the perturbed model, and a reset to the source model when the moving average of the
    second-step entropy falls below `reset_em` (model collapse). As in the official code, the BN layers of
    `layer4` of a ResNet (the last three blocks of a ViT) are not adapted. The official reset constant 0.2 is defined for 1000 classes;
    it is scaled by ln K / ln 1000 for the 10/100-class benchmarks.
    Cost: 2 forwards + 2 backwards per batch.
    """

    name = "SAR"

    def __init__(self, model: nn.Module, optim_cfg: OptimConfig, num_classes: int, rho: float = 0.05,
                 margin_ratio: float = 0.40, reset_em: float = 0.2) -> None:
        super().__init__()
        self.model = configure_norm_adaptation(clone_model(model))
        named = [(n, p) for n, p in trainable_named_params(self.model) if not sar_frozen(n)]
        for n, p in trainable_named_params(self.model):
            if sar_frozen(n):
                p.requires_grad_(False)
        self.params = [p for _, p in named]
        self.opt = make_adam(self.params, optim_cfg)
        self.rho = rho
        self.margin = margin_ratio * math.log(num_classes)
        self.reset_em = reset_em * math.log(num_classes) / math.log(1000)
        self.ema: Optional[float] = None
        self.model_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.opt_state = copy.deepcopy(self.opt.state_dict())
        self.n_resets = 0
        self.n_selected = 0
        self.n_seen = 0

    def _reset(self) -> None:
        self.model.load_state_dict(self.model_state, strict=True)
        self.opt.load_state_dict(copy.deepcopy(self.opt_state))
        self.ema = None
        self.n_resets += 1

    def adapt_batch(self, x: torch.Tensor) -> torch.Tensor:
        self.opt.zero_grad(set_to_none=True)
        logits = self.model(x)
        self.n_fwd += 1
        pred = logits.detach()
        ent = softmax_entropy(logits)
        keep1 = ent < self.margin
        self.n_seen += x.shape[0]
        if not keep1.any():
            return pred
        ent[keep1].mean().backward()
        self.n_bwd += 1
        # SAM first step: theta <- theta + rho * g / ||g||
        grads = [p.grad for p in self.params if p.grad is not None]
        if not grads:
            return pred
        gnorm = torch.norm(torch.stack([g.norm(2) for g in grads]), 2)
        scale = self.rho / (gnorm + 1e-12)
        e_ws = []
        with torch.no_grad():
            for p in self.params:
                e_w = p.grad * scale if p.grad is not None else None
                if e_w is not None:
                    p.add_(e_w)
                e_ws.append(e_w)
        self.opt.zero_grad(set_to_none=True)
        ent2 = softmax_entropy(self.model(x))[keep1]
        self.n_fwd += 1
        keep2 = ent2 < self.margin
        if keep2.any():
            loss2 = ent2[keep2].mean()
            v = float(loss2.detach())
            self.ema = v if self.ema is None else 0.9 * self.ema + 0.1 * v
            loss2.backward()
            self.n_bwd += 1
            self.n_selected += int(keep2.sum())
        with torch.no_grad():  # SAM second step: back to theta, then the base optimizer step
            for p, e_w in zip(self.params, e_ws):
                if e_w is not None:
                    p.sub_(e_w)
        if keep2.any():
            self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if self.ema is not None and self.ema < self.reset_em:
            self._reset()
        return pred

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def extra_log(self) -> Dict[str, object]:
        return {"sar_resets": self.n_resets, "sar_selected_fraction": self.n_selected / max(1, self.n_seen),
                "optimizer": self.opt.__class__.__name__}


# --------------------------------------------------------------------------------------
# RoTTA (Yuan et al., CVPR 2023)
# --------------------------------------------------------------------------------------
class RobustBN(nn.Module):
    """Robust batch normalisation of RoTTA: global statistics updated by an EMA (momentum `alpha`) of the
    test-batch statistics in train mode, used for normalisation; the stored statistics in eval mode."""

    def __init__(self, bn: nn.Module, alpha: float) -> None:
        super().__init__()
        self.alpha, self.eps = alpha, bn.eps
        self.weight = nn.Parameter(bn.weight.detach().clone())
        self.bias = nn.Parameter(bn.bias.detach().clone())
        self.register_buffer("mean", bn.running_mean.detach().clone())
        self.register_buffer("var", bn.running_var.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = [1, -1] + [1] * (x.dim() - 2)
        if self.training:
            dims = [0] + list(range(2, x.dim()))
            b_var, b_mean = torch.var_mean(x, dim=dims, unbiased=False)
            mean = (1 - self.alpha) * self.mean + self.alpha * b_mean
            var = (1 - self.alpha) * self.var + self.alpha * b_var
            self.mean.copy_(mean.detach())
            self.var.copy_(var.detach())
        else:
            mean, var = self.mean, self.var
        return (x - mean.view(shape)) / torch.sqrt(var.view(shape) + self.eps) * self.weight.view(shape) + self.bias.view(shape)


def _replace_bn(module: nn.Module, alpha: float) -> None:
    for name, child in module.named_children():
        if is_norm_layer(child) and getattr(child, "running_mean", None) is not None:
            setattr(module, name, RobustBN(child, alpha))
        else:
            _replace_bn(child, alpha)


class CSTU:
    """Category-balanced sampling with timeliness and uncertainty (RoTTA's memory bank)."""

    def __init__(self, capacity: int, num_classes: int, lambda_t: float = 1.0, lambda_u: float = 1.0) -> None:
        self.capacity, self.K = capacity, num_classes
        self.per_class = capacity / num_classes
        self.lambda_t, self.lambda_u = lambda_t, lambda_u
        self.data: List[List[list]] = [[] for _ in range(num_classes)]  # items: [x, uncertainty, age]

    def occupancy(self) -> int:
        return sum(len(d) for d in self.data)

    def score(self, age: float, unc: float) -> float:
        return self.lambda_t / (1 + math.exp(-age / self.capacity)) + self.lambda_u * unc / math.log(self.K)

    def add(self, x: torch.Tensor, cls: int, unc: float) -> None:
        new_score = self.score(0, unc)
        if self._remove(cls, new_score):
            self.data[cls].append([x, unc, 0])
        for d in self.data:
            for item in d:
                item[2] += 1

    def _remove_from(self, classes: List[int], score_base: float) -> bool:
        best_cls, best_idx, best = None, None, None
        for c in classes:
            for i, item in enumerate(self.data[c]):
                s = self.score(item[2], item[1])
                if best is None or s >= best:
                    best_cls, best_idx, best = c, i, s
        if best_cls is None:
            return True
        if best > score_base:
            self.data[best_cls].pop(best_idx)
            return True
        return False

    def _remove(self, cls: int, score: float) -> bool:
        if len(self.data[cls]) < self.per_class:
            if self.occupancy() < self.capacity:
                return True
            sizes = [len(d) for d in self.data]
            top = max(sizes)
            return self._remove_from([c for c in range(self.K) if sizes[c] == top], score)
        return self._remove_from([cls], score)

    def memory(self) -> Tuple[List[torch.Tensor], List[int]]:
        xs, ages = [], []
        for d in self.data:
            for item in d:
                xs.append(item[0])
                ages.append(item[2])
        return xs, ages


class RoTTA(CTTAMethod):
    """RoTTA, re-implemented from the official code (memory 64, nu 0.001, RBN alpha 0.05, update every 64
    samples, timeliness-reweighted teacher-student loss on strongly augmented memory samples)."""

    name = "RoTTA"

    def __init__(self, model: nn.Module, optim_cfg: OptimConfig, num_classes: int, seed: int = 0,
                 capacity: int = 64, nu: float = 0.001, alpha: float = 0.05, update_every: int = 64) -> None:
        super().__init__()
        self.model = clone_model(model).eval()
        _replace_bn(self.model, alpha)
        self.model.requires_grad_(False)
        for m in self.model.modules():
            if isinstance(m, RobustBN):
                m.weight.requires_grad_(True)
                m.bias.requires_grad_(True)
        self.params = [p for _, p in trainable_named_params(self.model)]
        self.teacher = clone_model(self.model)
        self.teacher.requires_grad_(False)
        self.opt = make_adam(self.params, optim_cfg)
        self.mem = CSTU(capacity, num_classes)
        self.nu, self.update_every = nu, update_every
        self.n_inst = 0
        self.n_updates = 0
        self.gen = torch.Generator().manual_seed(seed)
        self.bsz = 1

    def _update(self) -> None:
        xs, ages = self.mem.memory()
        if not xs:
            return
        self.model.train()
        self.teacher.train()
        x = torch.stack(xs)
        f = x.shape[0] / self.bsz
        with torch.no_grad():
            t_out = self.teacher(x)
        s_out = self.model(tta_augment(x, self.gen))
        self.n_fwd += 2 * f
        a = torch.tensor(ages, dtype=x.dtype, device=x.device)
        w = torch.exp(-a) / (1 + torch.exp(-a))
        loss = (-(t_out.softmax(1) * s_out.log_softmax(1)).sum(1) * w).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.n_bwd += f
        self.opt.step()
        with torch.no_grad():
            for t_p, s_p in zip(self.teacher.parameters(), self.model.parameters()):
                t_p.mul_(1 - self.nu).add_(s_p.detach(), alpha=self.nu)
        self.n_updates += 1

    def adapt_batch(self, x: torch.Tensor) -> torch.Tensor:
        self.bsz = x.shape[0]
        with torch.no_grad():
            self.model.eval()
            self.teacher.eval()
            out = self.teacher(x)
            self.n_fwd += 1
            p = out.softmax(1)
            pl = p.argmax(1).tolist()
            unc = (-(p * torch.log(p + 1e-6)).sum(1)).tolist()
        for i in range(x.shape[0]):
            self.mem.add(x[i].detach(), pl[i], unc[i])
            self.n_inst += 1
            if self.n_inst % self.update_every == 0:
                self._update()
        return out.detach()

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> torch.Tensor:
        self.teacher.eval()
        return self.teacher(x)

    def extra_log(self) -> Dict[str, object]:
        return {"rotta_updates": self.n_updates, "optimizer": self.opt.__class__.__name__}
