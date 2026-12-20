# Formal time and memory complexity of SwarmCDA (online / CTTA form)

Detailed complexity analysis behind Section 3 of the paper. The implementation is
`src/ctta/swarm_online.py`. The vector diagram is `report/figures/fig3_swarm_pipeline.pdf`
(regenerate it with `python experiments/generate_swarm_pipeline_diagram.py`).

## Notation

| Symbol | Meaning |
|---|---|
| $N$, $B$, $n_b=\lceil N/B\rceil$ | stream length, batch size, number of batches |
| $C_f$ | FLOPs of one forward pass of one sample; one backward pass costs $\approx 2C_f$ |
| $\lvert\theta\rvert$ | all network parameters; $d_a \ll \lvert\theta\rvert$ = adapted BN affine parameters |
| $A$ | activation memory of one sample kept for back-propagation |
| $P$, $E$, $D$ | swarm size, fitness evaluations per batch ($g^*$ + $E-1$ particles), weight dimension ($D=3$) |
| $K$ | number of classes |

## Per-batch time (Algorithm 1, one batch $x_b$)

| Step | Cost |
|---|---|
| 1. forward + prediction, entropies $H$, $H_m$ | $B C_f + O(BK)$ |
| 2. shift test on $h_b$ (EMA mean/variance) | $O(1)$ |
| 3. re-diversification (only when a shift is flagged) | $O(PD)$ |
| 4. term gradients $g_H$, $g_M$ (two backward passes over one graph); $g_A=2(\theta-\theta_0)$ in closed form | $4 B C_f + O(d_a)$ |
| 5. $E$ look-ahead candidates $\theta'_i=\text{Adam}(\theta, \lambda_H g_H-\lambda_M g_M+\lambda_A g_A)$ | $O(E d_a)$ |
| 5. fitness of each candidate (forward on $x_b$) | $E\,(B C_f + O(BK))$ |
| 5. p-best / g-best / velocity / position updates | $O(ED)$ |
| 6. commit Adam step with $g^*$ | $O(d_a)$ |

$$
T_{\text{batch}} = (5+E)\,B\,C_f + O\big(E\,d_a + (1+E)BK + PD\big) = O\big((5+E)\,B\,C_f\big),
$$

because $d_a \le BC_f$, $K \le C_f$ and $PD$ is a constant (8 x 3 = 24 numbers).
For the whole stream:

$$
T_{\text{stream}} = O\big((5+E)\,N\,C_f\big) \quad\text{i.e. linear in the stream length and independent of } P.
$$

In the generic form of a population-based optimizer, $O(T\cdot(N\cdot D+N\cdot C_{eval}))$ for $T$ iterations of
$N$ agents in $D$ dimensions, SwarmCDA runs $T=n_b$ iterations that each evaluate and move $N=E$ agents and
compute the two shared term gradients once:

$$
\text{Time}=O\big(n_b\,(E\cdot D+E\cdot C_{eval}+C_{grad})\big),\quad C_{eval}=B C_f,\ C_{grad}=4BC_f,\qquad
\text{Space}=O\big(P\cdot D+\lvert\theta\rvert+B\cdot A+d_a\big).
$$

The swarm size $P$ does not appear in the dominant term. Each batch evaluates only $E$
particles (round-robin), and the gradient of *every* particle is a linear combination of
the same three term gradients, so particles add no backward passes.
With the default $E=4$, a batch costs $9$ forward-pass equivalents.

## Memory

$$
M_{\text{SwarmCDA}} = \underbrace{\lvert\theta\rvert}_{\text{model}} + \underbrace{B A}_{\text{one graph}}
+ \underbrace{6\,d_a}_{\theta_0,\ m,\ v,\ g_H,\ g_M,\ \theta'} + \underbrace{O(PD)}_{\text{swarm}}
= O\big(\lvert\theta\rvert + BA + d_a + PD\big).
$$

The look-ahead candidates are evaluated one after another, so only one $\theta'$ ($d_a$ numbers) is
alive at a time, and no copy of the network is stored.

## Comparison with the baselines

| Method | Time per batch (fwd-equivalents) | Memory |
|---|---|---|
| Source-Only | $B C_f$ (1) | $\lvert\theta\rvert$ |
| BN-Adapt | $B C_f$ (1) | $\lvert\theta\rvert$ |
| Tent / SHOT-IM ($s$ steps) | $3s\,B C_f$ (3s) | $\lvert\theta\rvert + BA + 3d_a$ |
| EATA ($s$ steps) | $\le 3s\,B C_f$ (filtered samples skip backward) | $\lvert\theta\rvert + BA + 5d_a$ (+Fisher, anchor) |
| CoTTA ($N_{aug}$ augmentations, fraction $f$ of batches) | $(5+f N_{aug})\,B C_f$ | $\approx 6\lvert\theta\rvert + BA$ (student, teacher, anchor, source copy, Adam on all params) |
| **SwarmCDA** ($E$ evaluations) | $(5+E)\,B C_f$ | $\lvert\theta\rvert + BA + 6d_a + O(PD)$ |

Under the **matched budget** (`--budget matched`, the default) every adaptive method gets
SwarmCDA's 9 forward-equivalents per batch: Tent, SHOT-IM and EATA take $s=3$ gradient steps
(EATA is capped at 9 because filtered samples skip the backward pass), and CoTTA's $N_{aug}=\mathrm{round}(4/f)$
is calibrated to its measured trigger fraction $f$ (13 / 7 / 5 on CIFAR-10-C / CIFAR-100-C / Office-Home). The measured value is the `Fwd-eq./batch` column of the
results table. Under `--budget default` the baselines use their published settings ($s=1$, CoTTA $N_{aug}=32$).

## Offline (episodic) SwarmCDA, original submission

For each target domain $t$ with $n_t$ samples, adapter cost $C_a$ per sample, $K_{it}$ PSO iterations,
$e_s$ short epochs per fitness evaluation and $e_f$ final epochs:

$$
T_t = O\big(P K_{it}\, e_s\, n_t\, C_a + P K_{it}\,(n_{val} C_a + n_{val}K) + e_f\, n_t\, C_a\big),\qquad
M_t = O\big(\lvert\theta_a\rvert + B A_a + d^2\big),
$$

where $d^2$ is the stored source covariance used by CORAL. The online form removes the
$P K_{it}\, e_s$ factor, which is why it can run at batch-level latency.
