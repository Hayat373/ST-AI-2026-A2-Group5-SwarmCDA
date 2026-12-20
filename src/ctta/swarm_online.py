"""SwarmCDA-Online: sequential target-batch PSO with domain-shift swarm re-diversification.

Per incoming unlabeled batch x_b (shape B):
  1. Predict:   z = f_theta(x_b)                                    (1 forward)
  2. Detect:    h_b = mean normalised entropy of z; a two-sided EMA z-score test on h_b
                flags a domain shift (label-free, no domain boundaries given).
  3. Re-diversify (only if a shift is flagged and `rediversify` is on): keep g*, resample
                every other particle uniformly in the bounds, reset velocities, p-best
                fitness and the inertia schedule.
  4. Term gradients on the BN affine parameters theta:
                g_H = d H(z)/d theta,  g_M = d H_marg(z)/d theta     (2 backwards)
                g_A = 2 (theta - theta_0)                            (closed form, free)
     The gradient of L(lambda) = l_H H - l_M H_marg + l_A ||theta - theta_0||^2 is then
     g(lambda) = l_H g_H - l_M g_M + l_A g_A for *any* particle lambda = (l_H, l_M, l_A),
     so every particle costs no extra backward pass.
  5. Swarm step: g* plus (E-1) particles in round-robin order are scored. Each look-ahead
                theta' = AdamStep(theta, g(lambda_i)) is applied without committing and
                scored on x_b by the label-free fitness F(theta')    (E forwards)
                    entropy+diversity: F = H_marg/ln K - H/ln K   (default)
                    entropy-only:      F = -H/ln K                 (ablation)
                then p-best / g-best are updated and the particle moves
                    v <- w v + c1 r1 (p_i - x_i) + c2 r2 (g* - x_i),  x <- clip(x + v).
  6. Commit:    theta <- AdamStep(theta, g(g*)).
Cost per batch: (1 + E) forwards + 2 backwards = 5 + E forward-pass equivalents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call

from .common import clone_model, configure_norm_adaptation, marginal_entropy, softmax_entropy, trainable_named_params
from .methods import CTTAMethod, OptimConfig


@dataclass
class SwarmOnlineConfig:
    num_particles: int = 8
    evals_per_batch: int = 4  # E: g-best refresh + (E-1) particles per batch
    bounds: Sequence[Tuple[float, float]] = (
        (0.0, 2.0),  # lambda_H : conditional entropy minimisation
        (0.0, 2.0),  # lambda_M : marginal diversity maximisation
        (0.0, 5.0),  # lambda_A : anchor to the source BN parameters (anti-forgetting)
    )
    init_weights: Tuple[float, float, float] = (1.0, 1.0, 0.5)
    w_start: float = 0.72
    w_end: float = 0.35
    anneal_evals: int = 10  # inertia decays over a particle's first evaluations after a (re)start
    c1: float = 1.49
    c2: float = 1.49
    v_max_ratio: float = 0.25
    fitness: str = "ent_div"  # "ent_div" | "entropy" | "ent_div_stab"
    stab_gamma: float = 1.0  # weight of the prediction-stability penalty in "ent_div_stab"
    prequential: bool = False  # score look-ahead candidates on the NEXT batch (out-of-sample fitness)
    rediversify: bool = True
    use_pso: bool = True  # False -> fixed init_weights (no swarm search)
    search: str = "pso"  # "pso" | "random": equal-budget random search (same E, same bests, no velocity)
    oracle_rediv: bool = False  # DIAGNOSTIC ONLY: re-diversify at the TRUE domain boundaries (uses labels of
    #                             the stream structure that the real method never sees)
    shift_kappa: float = 3.0
    shift_ema: float = 0.1
    shift_min_std: float = 0.02
    shift_warmup: int = 5
    shift_cooldown: int = 10


class EntropyShiftDetector:
    """Two-sided EMA z-score test on the batch mean normalised entropy."""

    def __init__(self, cfg: SwarmOnlineConfig) -> None:
        self.cfg = cfg
        self.mu: Optional[float] = None
        self.var = cfg.shift_min_std ** 2
        self.n = 0
        self.since = 0

    def update(self, h: float) -> bool:
        c = self.cfg
        self.n += 1
        self.since += 1
        if self.mu is None:
            self.mu = h
            return False
        std = max(math.sqrt(self.var), c.shift_min_std)
        z = abs(h - self.mu) / std
        if self.n > c.shift_warmup and self.since > c.shift_cooldown and z > c.shift_kappa:
            self.mu, self.var, self.since = h, c.shift_min_std ** 2, 0
            return True
        d = h - self.mu
        self.mu += c.shift_ema * d
        self.var = (1 - c.shift_ema) * (self.var + c.shift_ema * d * d)
        return False


class SwarmCDAOnline(CTTAMethod):
    name = "SwarmCDA (Ours)"

    def __init__(
        self,
        model: nn.Module,
        optim_cfg: OptimConfig,
        cfg: SwarmOnlineConfig,
        seed: int = 0,
        name: Optional[str] = None,
    ) -> None:
        super().__init__()
        if name:
            self.name = name
        self.cfg = cfg
        self.ocfg = optim_cfg
        self.model = configure_norm_adaptation(clone_model(model))
        named = trainable_named_params(self.model)
        self.pnames = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.theta0 = [p.detach().clone() for p in self.params]
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

        self.rng = np.random.default_rng(seed)
        b = np.asarray(cfg.bounds, dtype=np.float64)
        self.lo, self.hi = b[:, 0], b[:, 1]
        self.vmax = cfg.v_max_ratio * (self.hi - self.lo)
        self.dim = b.shape[0]
        self.init = np.clip(np.asarray(cfg.init_weights, dtype=np.float64), self.lo, self.hi)
        self._init_swarm(keep=None)
        self.detector = EntropyShiftDetector(cfg)
        self.batch_idx = 0
        self.shift_batches: List[int] = []
        self.oracle_batches: List[int] = []
        self.gbest_trace: List[List[float]] = []
        self.fit_trace: List[List[float]] = []  # per batch: [F(g*), mean F of the evaluated particles]
        self.pending = None  # prequential mode: [(particle index or -1 for g*, look-ahead params)]

    # ----- swarm state -----------------------------------------------------------------
    def _init_swarm(self, keep: Optional[np.ndarray]) -> None:
        P = self.cfg.num_particles
        self.pos = self.rng.uniform(self.lo, self.hi, size=(P, self.dim))
        self.pos[0] = self.init if keep is None else keep
        self.vel = self.rng.uniform(-self.vmax, self.vmax, size=(P, self.dim))
        self.pbest = self.pos.copy()
        self.pbest_fit = np.full(P, -np.inf)
        self.gbest = self.pos[0].copy()
        self.gbest_fit = -np.inf
        self.evals = np.zeros(P, dtype=np.int64)
        self.ptr = 1 % P

    def _rediversify(self) -> None:
        self._init_swarm(keep=self.gbest.copy())
        self.pending = None

    # ----- optimisation helpers --------------------------------------------------------
    def _combine(self, lam: np.ndarray, g_h, g_m) -> List[torch.Tensor]:
        l_h, l_m, l_a = (float(v) for v in lam)
        return [
            l_h * gh - l_m * gm + l_a * 2.0 * (p.detach() - p0)
            for gh, gm, p, p0 in zip(g_h, g_m, self.params, self.theta0)
        ]

    def _adam(self, grads: List[torch.Tensor], commit: bool) -> List[torch.Tensor]:
        c = self.ocfg
        t = self.t + 1
        out = []
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if c.weight_decay:
                g = g + c.weight_decay * p.detach()
            m = c.beta1 * self.m[i] + (1 - c.beta1) * g
            v = c.beta2 * self.v[i] + (1 - c.beta2) * g * g
            m_hat = m / (1 - c.beta1 ** t)
            v_hat = v / (1 - c.beta2 ** t)
            new_p = p.detach() - c.lr * m_hat / (v_hat.sqrt() + 1e-8)
            if commit:
                self.m[i], self.v[i] = m, v
                p.data.copy_(new_p)
            out.append(new_p)
        if commit:
            self.t = t
        return out

    def _fitness(self, logits: torch.Tensor, ref_logp: Optional[torch.Tensor] = None) -> float:
        log_k = math.log(max(2, logits.shape[1]))
        h = float(softmax_entropy(logits).mean()) / log_k
        if self.cfg.fitness == "entropy":
            return -h
        if self.cfg.fitness in ("ent_div", "ent_div_stab"):
            f = float(marginal_entropy(logits)) / log_k - h
            if self.cfg.fitness == "ent_div_stab" and ref_logp is not None:
                # stability: KL(current predictions || candidate predictions), normalised by ln K
                kl = (ref_logp.exp() * (ref_logp - logits.log_softmax(1))).sum(1).mean()
                f -= self.cfg.stab_gamma * float(kl) / log_k
            return f
        raise ValueError(f"unknown fitness {self.cfg.fitness}")

    def _score(self, x: torch.Tensor, cand: List[torch.Tensor], ref_logp: Optional[torch.Tensor]) -> float:
        with torch.no_grad():
            logits = functional_call(self.model, dict(zip(self.pnames, cand)), (x,))
        self.n_fwd += 1
        return self._fitness(logits, ref_logp)

    def _evaluate(self, x: torch.Tensor, lam: np.ndarray, g_h, g_m, ref_logp=None) -> float:
        return self._score(x, self._adam(self._combine(lam, g_h, g_m), commit=False), ref_logp)

    def _update_particle(self, i: int, fit: float) -> None:
        self.evals[i] += 1
        if fit > self.pbest_fit[i]:
            self.pbest_fit[i], self.pbest[i] = fit, self.pos[i].copy()
        if fit > self.gbest_fit:
            self.gbest_fit, self.gbest = fit, self.pos[i].copy()
        self._move(i)

    def _move(self, i: int) -> None:
        c = self.cfg
        if c.search == "random":  # equal-budget random search with elitism: bests are kept, no velocity
            self.pos[i] = self.rng.uniform(self.lo, self.hi)
            return
        frac = min(1.0, self.evals[i] / max(1, c.anneal_evals))
        w = c.w_start - (c.w_start - c.w_end) * frac
        r1, r2 = self.rng.random(self.dim), self.rng.random(self.dim)
        self.vel[i] = w * self.vel[i] + c.c1 * r1 * (self.pbest[i] - self.pos[i]) + c.c2 * r2 * (self.gbest - self.pos[i])
        self.vel[i] = np.clip(self.vel[i], -self.vmax, self.vmax)
        new = self.pos[i] + self.vel[i]
        out = (new < self.lo) | (new > self.hi)
        self.pos[i] = np.clip(new, self.lo, self.hi)
        self.vel[i][out] *= -0.25

    # ----- CTTA interface --------------------------------------------------------------
    def on_true_boundary(self) -> None:
        """Called by the runner at the first batch of every target domain after the first one."""
        if self.cfg.oracle_rediv and self.cfg.use_pso:
            self.oracle_batches.append(self.batch_idx + 1)
            self._rediversify()

    def adapt_batch(self, x: torch.Tensor) -> torch.Tensor:
        self.batch_idx += 1
        logits = self.model(x)
        self.n_fwd += 1
        h_cond = softmax_entropy(logits).mean()
        h_marg = marginal_entropy(logits)

        h_norm = float(h_cond.detach()) / math.log(max(2, logits.shape[1]))
        if self.detector.update(h_norm):
            self.shift_batches.append(self.batch_idx)
            if self.cfg.use_pso and self.cfg.rediversify:
                self._rediversify()

        g_h = torch.autograd.grad(h_cond, self.params, retain_graph=True)
        g_m = torch.autograd.grad(h_marg, self.params)
        self.n_bwd += 2

        ref_logp = logits.detach().log_softmax(1) if self.cfg.fitness == "ent_div_stab" else None
        if self.cfg.use_pso and self.cfg.prequential:
            P, E = self.cfg.num_particles, max(1, self.cfg.evals_per_batch)
            # 1) score the candidates built on the PREVIOUS batch on this new batch (out-of-sample)
            if self.pending is not None:
                fits = []
                for i, cand in self.pending:
                    fit = self._score(x, cand, ref_logp)
                    fits.append(fit)
                    if i < 0:
                        self.gbest_fit = fit
                    else:
                        self._update_particle(i, fit)
                self.fit_trace.append([round(float(self.gbest_fit), 5), round(float(np.mean(fits)), 5)])
            # 2) build this batch's candidates (no forward pass now; scored on the next batch)
            pend = [(-1, self._adam(self._combine(self.gbest, g_h, g_m), commit=False))]
            for _ in range(E - 1):
                i = self.ptr
                self.ptr = (self.ptr + 1) % P
                pend.append((i, self._adam(self._combine(self.pos[i], g_h, g_m), commit=False)))
            self.pending = pend
        elif self.cfg.use_pso:
            P, E = self.cfg.num_particles, max(1, self.cfg.evals_per_batch)
            # 1) refresh g* on this batch so every comparison below is on the same data
            self.gbest_fit = self._evaluate(x, self.gbest, g_h, g_m, ref_logp)
            # 2) score (E-1) particles round-robin, update bests, move them
            fits = [self.gbest_fit]
            for _ in range(E - 1):
                i = self.ptr
                self.ptr = (self.ptr + 1) % P
                fit = self._evaluate(x, self.pos[i], g_h, g_m, ref_logp)
                fits.append(fit)
                self._update_particle(i, fit)
            self.fit_trace.append([round(float(self.gbest_fit), 5), round(float(np.mean(fits)), 5)])

        lam = self.gbest if self.cfg.use_pso else self.init
        self._adam(self._combine(lam, g_h, g_m), commit=True)
        self.gbest_trace.append([float(v) for v in lam])
        return logits.detach()

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def extra_log(self) -> Dict[str, object]:
        trace = np.asarray(self.gbest_trace) if self.gbest_trace else np.zeros((0, self.dim))
        return {
            "shift_batches": self.shift_batches,
            "oracle_rediv_batches": self.oracle_batches,
            "gbest_trace_every10": trace[::10].round(4).tolist(),
            "fit_trace": self.fit_trace,
        }
