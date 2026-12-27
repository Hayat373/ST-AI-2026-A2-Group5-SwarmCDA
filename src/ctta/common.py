"""Shared utilities for the online continual test-time adaptation (CTTA) protocol.

Every method sees the target stream one batch at a time, predicts the batch and then
adapts (predict-then-adapt, as in Tent/CoTTA/EATA). No target labels are ever used for
adaptation; labels are only used afterwards to score the predictions.

Compute accounting: every method counts its forward passes (`n_fwd`) and backward passes
(`n_bwd`) over the batch. One backward pass costs about two forward passes, so the
compute of a batch is measured in forward-pass equivalents: `cost = n_fwd + 2 * n_bwd`.
This number is used to give every method the same budget (see `budget.py`).
"""

from __future__ import annotations

import copy
import math
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BWD_COST = 2.0  # forward-pass equivalents of one backward pass


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-sample Shannon entropy of the softmax prediction, shape (B,)."""
    log_p = F.log_softmax(logits, dim=1)
    return -(log_p.exp() * log_p).sum(dim=1)


def marginal_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy of the batch-mean prediction (the diversity term of SHOT-IM / MEDM)."""
    p_mean = F.softmax(logits, dim=1).mean(dim=0).clamp_min(1e-8)
    return -(p_mean * p_mean.log()).sum()


def normalized_im_terms(logits: torch.Tensor) -> Tuple[float, float]:
    """(conditional entropy, marginal entropy), both divided by ln(K) so they lie in [0, 1]."""
    log_k = math.log(max(2, logits.shape[1]))
    return (
        float(softmax_entropy(logits).mean().item()) / log_k,
        float(marginal_entropy(logits).item()) / log_k,
    )


def is_bn_layer(m: nn.Module) -> bool:
    return isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))


def is_norm_layer(m: nn.Module) -> bool:
    """Normalization layers whose affine parameters are adapted: BN (CNNs) and LayerNorm/GroupNorm (ViT),
    as in Tent/EATA/SAR."""
    return is_bn_layer(m) or isinstance(m, (nn.LayerNorm, nn.GroupNorm))


def configure_norm_adaptation(model: nn.Module) -> nn.Module:
    """Tent-style setup: train mode, batch statistics in every BN layer, only BN affine trainable."""
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if is_norm_layer(m):
            m.requires_grad_(True)
        if is_bn_layer(m):
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
        elif isinstance(m, nn.Dropout):
            m.eval()
    return model


def configure_full_adaptation(model: nn.Module) -> nn.Module:
    """CoTTA-style setup: every parameter trainable, BN uses batch statistics."""
    model.train()
    model.requires_grad_(True)
    for m in model.modules():
        if is_bn_layer(m):
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
        elif isinstance(m, nn.Dropout):
            m.eval()
    return model


def trainable_named_params(model: nn.Module) -> List[Tuple[str, nn.Parameter]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def clone_model(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def batches(n: int, batch_size: int) -> Iterable[Tuple[int, int]]:
    for start in range(0, n, batch_size):
        yield start, min(n, start + batch_size)
