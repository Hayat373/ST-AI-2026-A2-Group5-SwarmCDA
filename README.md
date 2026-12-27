# ADDIS ABABA UNIVERSITY
## College of Technology and Built Environment
### School of Information Technology and Engineering

**Course:** Selected Topics in AI | Assignment 2 (revised submission)

**Project title:** SwarmCDA: Online Particle Swarm Loss Weighting for Continual Test-Time Adaptation

**Registered metaheuristic:** Particle Swarm Optimization (PSO)

**Problem:** Continual (test-time) domain adaptation: label-free weighting of the adaptation loss on an unlabeled stream of shifting domains

**Paper:** [`report/Group5_SwarmCDA_Paper.pdf`](report/Group5_SwarmCDA_Paper.pdf) (LaTeX source: [`report/Group5_SwarmCDA_Paper.tex`](report/Group5_SwarmCDA_Paper.tex))

**Repository:** https://github.com/Hayat373/ST-AI-2026-A2-Group5-SwarmCDA

**Zenodo:** this version (v3.0.0) [10.5281/zenodo.25682301](https://doi.org/10.5281/zenodo.25682301); previous version (v2.0.0) [10.5281/zenodo.25462014](https://doi.org/10.5281/zenodo.25462014); first submission [10.5281/zenodo.24922036](https://doi.org/10.5281/zenodo.24922036)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25682301.svg)](https://doi.org/10.5281/zenodo.25682301)

### Group roster

| No. | Full student name | Student ID |
|---:|---|---|
| 1 | Hayat Ahmedjara | UGR/3885/15 |
| 2 | Blen Nigussie | UGR/3480/15 |
| 3 | Eleni Abebe | UGR/2233/15 |
| 4 | Feven Muluken | UGR/8442/15 |
| 5 | Sinsine Wono | UGR/6097/15 |

Each member's contribution is listed in the contribution matrix on page 1 of the paper.

## Overview

**SwarmCDA-Online** adapts a source model to an unlabeled stream whose domain changes without notice
(CIFAR-10-C and CIFAR-100-C: 15 corruptions at severity 5; Office-Home: Art, Clipart, Product, Real World).
Only the BatchNorm affine parameters θ_a are adapted, with the label-free loss

    L(λ) = λ_H · H  −  λ_M · H_marg  +  λ_A · ‖θ_a − θ_a0‖²,      λ = (λ_H, λ_M, λ_A) ∈ [0,2] × [0,2] × [0,5]

(H: mean prediction entropy, H_marg: entropy of the mean prediction, last term: anchor to the source parameters).
A persistent swarm of P = 8 particles searches λ while the stream runs. For every batch:

1. predict with the current model and feed the batch entropy to a two-sided EMA z-score shift detector;
2. if a shift is flagged, re-diversify the swarm (keep the global best g\*, resample the other particles in Ω);
3. compute the gradients of the three loss terms once (2 backward passes);
4. score g\* and E − 1 = 3 particles with a one-step Adam look-ahead, fitness F = (H_marg − H) / ln K;
5. update personal and global bests, then move the particles (inertia 0.72 → 0.35, c1 = c2 = 1.49, velocity clamp);
6. commit the Adam step with the weights g\*.

One batch costs 9 forward-pass equivalents. The baselines (Source-Only, BN-Adapt, Tent, SHOT-IM, EATA, CoTTA)
run under the same per-batch cost cap (Tent, SHOT-IM and EATA take 3 gradient steps per batch; EATA's cost is capped;
CoTTA's number of augmentations is calibrated to the measured trigger rate on each benchmark). The paper gives the
time and memory complexity (Section 3) and the budget accounting (Section 4); see also [`docs/COMPLEXITY.md`](docs/COMPLEXITY.md).

Evaluation: online error, backward transfer (BWT), source forgetting and per-batch latency over 30 independent runs
per benchmark (run r uses domain order r and seed 2026 + r), two-sided Wilcoxon signed-rank tests paired by run with
Holm correction over the six baselines, bootstrap 95 % confidence intervals, Win/Tie/Loss tables, and the ablations
entropy-only vs entropy + diversity fitness, static PSO vs re-diversification, fixed weights, and equal-budget random search,
plus an oracle re-diversification diagnostic (CIFAR-100-C and Office-Home).

## Results

All numbers in the paper are generated, not typed: [`experiments/analyze_ctta.py`](experiments/analyze_ctta.py) reads
the per-run logs in `results/ctta/` and writes

* the tables `report/tables/ctta_*.tex` (main results, Win/Tie/Loss, ablation, summary, detector, latency, tuning),
* the figures `report/figures/ctta_*.{pdf,svg}` (boxplots, per-domain error, error trajectories, swarm convergence),
* `report/tables/ctta_numbers_matched.tex`, the numbers quoted in the text of the paper.

Main findings (30 runs per benchmark, Wilcoxon signed-rank tests paired by run, Holm-corrected):

* **Matched budget (9 forward-pass equivalents per batch):** SwarmCDA has the lowest online error on CIFAR-100-C
  (32.77 % vs. 33.40 % for CoTTA), is second to CoTTA on CIFAR-10-C (18.48 % vs. 17.85 %) while beating the other five
  baselines, and on Office-Home beats Source-Only, Tent and EATA by small margins and ties the rest (14/3/1 Win/Tie/Loss).
* **One gradient step per batch** (the baselines' published setting, `results/ctta/cifar100c/default/`): on CIFAR-100-C
  SHOT-IM (32.66 %) and EATA (32.66 %) are not significantly different from SwarmCDA (Holm p = 0.560) at a third of its
  cost; Tent (34.57 %) stays significantly worse. SwarmCDA's CIFAR-100-C lead therefore depends on the matched budget.
  On Office-Home (`results/ctta/office_home/default/`) one-step Tent (41.78 %) and EATA (41.79 %) are not significantly
  different from SwarmCDA (41.78 %), so its matched-budget wins over them vanish, and one-step SHOT-IM (41.75 %) is
  0.03 points better (Holm p = 0.005). CIFAR-10-C was not re-run with one step.
* **Ablations:** the diversity term matters (entropy-only fitness is worse on both CIFAR benchmarks); the swarm beats
  fixed weights (by 0.91 points) and equal-budget random search (by 0.35 points) on CIFAR-10-C, but on CIFAR-100-C both
  beat it (fixed weights 32.00 %, which is also 0.66 points below one-step SHOT-IM and EATA); re-diversification has no
  measurable effect, even when triggered at every true domain boundary (oracle: -0.05 points, p = 0.339).

## Repository structure

```text
ST-AI-2026-A2-Group5-SwarmCDA/
├── README.md, CITATION.cff, LICENSE, requirements.txt
├── src/ctta/                      SwarmCDA-Online and the baselines
│   ├── swarm_online.py            online PSO, look-ahead fitness, shift detector, re-diversification
│   ├── methods.py                 Source-Only, BN-Adapt, Tent, SHOT-IM, EATA, CoTTA
│   ├── benchmarks.py              CIFAR-10-C / CIFAR-100-C / Office-Home streams, domain orders
│   └── runner.py                  matched budget, method registry, one run -> metrics
├── experiments/
│   ├── run_ctta.py                runs (method x domain order), one JSON log per run, finished runs skipped
│   ├── analyze_ctta.py            statistics, LaTeX tables, figures, number macros for the paper
│   ├── merge_results.py           merges the run notebooks' result zips into results/, reports coverage
│   ├── generate_swarm_pipeline_diagram.py   Fig. 2 (vector)
│   └── generate_prisma_diagram.py           Fig. 1 (PRISMA flow)
├── notebooks/
│   ├── runs/                      the 10 executed Kaggle notebooks that produced the CTTA logs (with their outputs)
│   ├── Run_On_Colab_GPU.ipynb, Run_On_Kaggle_GPU.ipynb, executed/   first submission (offline method)
├── results/
│   ├── ctta/<benchmark>/matched/  one JSON per (method, order): online error, BWT, latency, swarm traces
│   ├── ctta/<benchmark>/default/  Tent, SHOT-IM, EATA with one gradient step per batch (budget check)
│   ├── env_*.txt                  Python and package versions recorded by each run notebook
│   ├── ctta_latency/<benchmark>/  latency measured with one process alone on one GPU
│   └── office_home/, synthetic/, ...   first submission
├── report/
│   └── Group5_SwarmCDA_Paper.tex / .pdf, figures/, tables/
└── docs/
    └── COMPLEXITY.md              Big-O time and memory, budget accounting
```

## Reproduce

### Setup

```bash
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install git+https://github.com/RobustBench/robustbench.git   # CIFAR source models (pinned commit: see requirements.txt)
```

### 1. Smoke test (CPU, about a minute)

```bash
python experiments/run_ctta.py --benchmark synthetic --n-perms 6
python experiments/analyze_ctta.py --benchmarks synthetic --no-export
```

### 2. Data

* CIFAR-10-C (https://zenodo.org/records/2535967) and CIFAR-100-C (https://zenodo.org/records/3555552),
  extracted to `data/CIFAR-10-C/` and `data/CIFAR-100-C/`. The RobustBench source models are downloaded on first use.
* Office-Home (`OfficeHomeDataset_10072016`, folders `Art`, `Clipart`, `Product`, `Real World`): cache frozen ResNet-50 features once:
  ```bash
  python experiments/extract_features.py --dataset office_home \
      --data-root /path/to/OfficeHomeDataset_10072016 --cache-dir data/cache/office_home
  ```

### 3. Runs (GPU)

The paper's setting: 30 domain orders, 2,000 streamed images per corruption, matched budget.

```bash
for B in cifar10c cifar100c; do
  python experiments/run_ctta.py --benchmark $B --data-root data --n-perms 30 --n-stream 2000 --budget matched --suite all
done
python experiments/run_ctta.py --benchmark office_home --cache-dir data/cache/office_home --n-perms 30 --budget matched --suite all
# oracle diagnostic (CIFAR-100-C and Office-Home)
python experiments/run_ctta.py --benchmark cifar100c --data-root data --n-perms 30 --n-stream 2000 \
    --methods "Diag: Oracle re-div (true boundaries)"
python experiments/run_ctta.py --benchmark office_home --cache-dir data/cache/office_home --n-perms 30 \
    --methods "Diag: Oracle re-div (true boundaries)"
# budget check: Tent, SHOT-IM and EATA with ONE gradient step per batch (their published setting) -> results/ctta/<benchmark>/default
python experiments/run_ctta.py --benchmark cifar100c --data-root data --n-perms 30 --n-stream 2000 \
    --budget default --methods "Tent,SHOT-IM,EATA"
python experiments/run_ctta.py --benchmark office_home --cache-dir data/cache/office_home --n-perms 30 \
    --budget default --methods "Tent,SHOT-IM,EATA"
# design study on 4 extra validation corruptions (speckle noise, Gaussian blur, spatter, saturate), not in the 15 test corruptions
python experiments/run_ctta.py --benchmark cifar10c_val --data-root data --n-perms 5 --n-stream 2000 --suite tune
```

Office-Home has only 24 distinct domain orders; runs 24–29 repeat orders 0–5 with a new source/held-out split
and a newly trained source head. Every (method, order) run is its own file and finished runs are skipped, so runs can be split with
`--perms 10,11,12` and merged by copying the JSON files into one folder. Latency for the clean-latency
table is measured with `--output-dir results/ctta_latency/<benchmark>` and one process alone on the GPU.

The GPU runs were executed as ten self-contained Kaggle notebooks, kept with their outputs in
[`notebooks/runs/`](notebooks/runs/) (each carries the project code and downloads its data);
`notebooks/runs/make_run_notebooks.py` writes blank copies to `notebooks/runs/blank/`. The result zips are merged with

```bash
python experiments/merge_results.py results_*.zip      # --check: coverage report only
```

| Notebook | Runs |
|---|---|
| `cifar10c_orders10-14` … `cifar10c_orders25-29` | CIFAR-10-C, orders 10–29 (five orders each), all methods |
| `cifar100c_orders10-19` | CIFAR-100-C, orders 10–19, all methods |
| `cifar100c_orders20-29_and_office_home` | CIFAR-100-C, orders 20–29; Office-Home, all orders; Office-Home clean latency |
| `cifar_orders00-09_eata_cotta_random_search` | EATA, CoTTA and random search (final settings) on orders 0–9 of both CIFAR benchmarks; oracle diagnostic on CIFAR-100-C |
| `design_study_and_clean_latency` | Design study on the validation corruptions; clean latency on CIFAR-10-C and CIFAR-100-C |
| `budget_check_one_step_cifar100c`, `budget_check_one_step_office_home` | Tent, SHOT-IM, EATA with one gradient step per batch |

### 3b. Pre-submission revision runs (published settings, newer baselines, long streams, ImageNet-C)

| Review item | Code |
|---|---|
| Baselines at their published setting (1 step; EATA with SGD; CoTTA with 32 augmentations) | `--budget published` (`src/ctta/runner.py::published_optim`) |
| Newer baselines SAR (ICLR 2023) and RoTTA (CVPR 2023) | `src/ctta/methods.py::SAR`, `RoTTA` |
| Stability-aware fitness: next-batch scoring, prediction-stability penalty, anchor floor λ_A ≥ 0.5 | `SwarmCDA-S (stable fitness)` in `src/ctta/runner.py::VARIANTS` |
| Standard 10,000-image streams; gradual and recurring shifts | `--protocol full / gradual / recurring` (`src/ctta/benchmarks.py`) |
| ImageNet-C (ResNet-50, 5,000 images per corruption) | `--benchmark imagenetc`; data: `experiments/download_imagenetc.py` |
| ViT-B/16 backbone on ImageNet-C (LayerNorm adaptation; SAR's ViT optimizer setting) | `--benchmark imagenetc_vit` (`src/ctta/benchmarks.py::load_vit_b16`) |

```bash
python experiments/run_ctta.py --benchmark cifar100c --data-root data --n-perms 30 --budget published --suite revision
python experiments/run_ctta.py --benchmark cifar100c --data-root data --n-perms 30 --budget published --suite revision --protocol gradual
python experiments/analyze_revision.py          # report/tables/rev_*.tex, rev_numbers.tex
```

The Kaggle notebooks for these runs are in [`notebooks/revision/`](notebooks/revision/README.md).

**Note on the SwarmCDA-S logs.** In each SwarmCDA-S JSON log, `meta.swarm_config` shows the base configuration
(in-sample fitness, no anchor floor). The variant settings (next-batch scoring, stability term, λ_A ≥ 0.5) are
applied in `src/ctta/runner.py` (`VARIANTS`) when the method is built, as the logged anchor trace
(`gbest_trace_every10`, which stays at λ_A = 0.5) shows.

### 4. Tables, figures, paper

```bash
python experiments/analyze_ctta.py --benchmarks cifar10c,cifar100c,office_home --budget matched
python experiments/paper_figures.py              # Figs. 3-4 of the IEEE Access manuscript at print size
python experiments/generate_swarm_pipeline_diagram.py
python experiments/generate_prisma_diagram.py
cd report && latexmk -pdf Group5_SwarmCDA_Paper.tex        # or upload the .tex, figures/ and tables/ to Overleaf
```

## Reviewer requests and where they are addressed

| Reviewer request | Where |
|---|---|
| Source-Only, Tent, CoTTA, SHOT-IM, EATA (+ BN-Adapt) | `src/ctta/methods.py`; paper Section 4 |
| CIFAR-10-C / CIFAR-100-C 15-corruption streams, Office-Home | `src/ctta/benchmarks.py` |
| Matched compute | `src/ctta/runner.py::make_budget`; the `Fwd-eq./batch` column of the result tables |
| Online error, BWT / forgetting, latency, mean ± std over ≥ 10 orders | `src/ctta/runner.py::run_stream`; 30 orders per benchmark |
| Wilcoxon (p < 0.05) Win/Tie/Loss tables | `experiments/analyze_ctta.py` (Holm-corrected, bootstrap CI) |
| Ablations: entropy-only vs entropy + diversity fitness; static PSO vs re-diversification | `src/ctta/runner.py::ABLATIONS`; ablation tables |
| Vector diagram of the batch-wise update and re-diversification | `experiments/generate_swarm_pipeline_diagram.py` → `report/figures/fig3_swarm_pipeline.{pdf,svg}` |
| Formal Big-O time and memory | paper Section 3; `docs/COMPLEXITY.md` |
| Matched budget vs the baselines' published one-step setting | `--budget default` runs in `results/ctta/{cifar100c,office_home}/default/`; paper Tables "budget check" (`report/tables/ctta_onestep*.tex`) |

## Archive: offline SwarmCDA (first submission)

The first submission searched four loss weights (CORAL alignment, conditional entropy, marginal diversity,
forgetting regularization) offline, once per domain, with a residual adapter over a frozen ResNet-50.
Its code (`src/pso.py`, `src/swarm_cda.py`, `src/fitness.py`, `src/losses.py`, `src/baselines.py`,
`experiments/run_experiments.py`, `reproduce_all.py`), logs and notebooks are kept unchanged. The results below
belong to that method and protocol, not to the revised paper.

#### Reproduce: synthetic benchmark

This benchmark runs on CPU and is the quickest way to test the complete pipeline:

```bash
python reproduce_all.py --benchmark synthetic --runs 5 --particles 8 --iterations 5
```

#### Reproduce: Office-Home benchmark

The Office-Home images are not included in the repository. Download
`OfficeHomeDataset_10072016` and extract it so that `Art`, `Clipart`, `Product`,
and `Real World` are inside the same dataset folder.

First cache frozen ResNet-50 features:

```bash
python experiments/extract_features.py \
  --dataset office_home \
  --data-root /path/to/OfficeHomeDataset_10072016 \
  --cache-dir data/cache/office_home
```# ADDIS ABABA UNIVERSITY
## College of Technology and Built Environment
### School of Information Technology and Engineering

**Course:** Selected Topics in AI | Assignment 2 (revised submission)

**Project title:** SwarmCDA: Online Particle Swarm Loss Weighting for Continual Test-Time Adaptation

**Registered metaheuristic:** Particle Swarm Optimization (PSO)

**Problem:** Continual (test-time) domain adaptation: label-free weighting of the adaptation loss on an unlabeled stream of shifting domains

**Paper:** [`report/Group5_SwarmCDA_Paper.pdf`](report/Group5_SwarmCDA_Paper.pdf) (LaTeX source: [`report/Group5_SwarmCDA_Paper.tex`](report/Group5_SwarmCDA_Paper.tex))

**Repository:** https://github.com/Hayat373/ST-AI-2026-A2-Group5-SwarmCDA

**Zenodo:** this version (v3.0.0) [10.5281/zenodo.25682301](https://doi.org/10.5281/zenodo.25682301); previous version (v2.0.0) [10.5281/zenodo.25462014](https://doi.org/10.5281/zenodo.25462014); first submission [10.5281/zenodo.24922036](https://doi.org/10.5281/zenodo.24922036)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25682301.svg)](https://doi.org/10.5281/zenodo.25682301)

### Group roster

| No. | Full student name | Student ID |
|---:|---|---|
| 1 | Hayat Ahmedjara | UGR/3885/15 |
| 2 | Blen Nigussie | UGR/3480/15 |
| 3 | Eleni Abebe | UGR/2233/15 |
| 4 | Feven Muluken | UGR/8442/15 |
| 5 | Sinsine Wono | UGR/6097/15 |

Each member's contribution is listed in the contribution matrix on page 1 of the paper.

## Overview

**SwarmCDA-Online** adapts a source model to an unlabeled stream whose domain changes without notice
(CIFAR-10-C and CIFAR-100-C: 15 corruptions at severity 5; Office-Home: Art, Clipart, Product, Real World).
Only the BatchNorm affine parameters θ_a are adapted, with the label-free loss

    L(λ) = λ_H · H  −  λ_M · H_marg  +  λ_A · ‖θ_a − θ_a0‖²,      λ = (λ_H, λ_M, λ_A) ∈ [0,2] × [0,2] × [0,5]

(H: mean prediction entropy, H_marg: entropy of the mean prediction, last term: anchor to the source parameters).
A persistent swarm of P = 8 particles searches λ while the stream runs. For every batch:

1. predict with the current model and feed the batch entropy to a two-sided EMA z-score shift detector;
2. if a shift is flagged, re-diversify the swarm (keep the global best g\*, resample the other particles in Ω);
3. compute the gradients of the three loss terms once (2 backward passes);
4. score g\* and E − 1 = 3 particles with a one-step Adam look-ahead, fitness F = (H_marg − H) / ln K;
5. update personal and global bests, then move the particles (inertia 0.72 → 0.35, c1 = c2 = 1.49, velocity clamp);
6. commit the Adam step with the weights g\*.

One batch costs 9 forward-pass equivalents. The baselines (Source-Only, BN-Adapt, Tent, SHOT-IM, EATA, CoTTA)
run under the same per-batch cost cap (Tent, SHOT-IM and EATA take 3 gradient steps per batch; EATA's cost is capped;
CoTTA's number of augmentations is calibrated to the measured trigger rate on each benchmark). The paper gives the
time and memory complexity (Section 3) and the budget accounting (Section 4); see also [`docs/COMPLEXITY.md`](docs/COMPLEXITY.md).

Evaluation: online error, backward transfer (BWT), source forgetting and per-batch latency over 30 independent runs
per benchmark (run r uses domain order r and seed 2026 + r), two-sided Wilcoxon signed-rank tests paired by run with
Holm correction over the six baselines, bootstrap 95 % confidence intervals, Win/Tie/Loss tables, and the ablations
entropy-only vs entropy + diversity fitness, static PSO vs re-diversification, fixed weights, and equal-budget random search,
plus an oracle re-diversification diagnostic (CIFAR-100-C and Office-Home).

## Results

All numbers in the paper are generated, not typed: [`experiments/analyze_ctta.py`](experiments/analyze_ctta.py) reads
the per-run logs in `results/ctta/` and writes

* the tables `report/tables/ctta_*.tex` (main results, Win/Tie/Loss, ablation, summary, detector, latency, tuning),
* the figures `report/figures/ctta_*.{pdf,svg}` (boxplots, per-domain error, error trajectories, swarm convergence),
* `report/tables/ctta_numbers_matched.tex`, the numbers quoted in the text of the paper.

Main findings (30 runs per benchmark, Wilcoxon signed-rank tests paired by run, Holm-corrected):

* **Matched budget (9 forward-pass equivalents per batch):** SwarmCDA has the lowest online error on CIFAR-100-C
  (32.77 % vs. 33.40 % for CoTTA), is second to CoTTA on CIFAR-10-C (18.48 % vs. 17.85 %) while beating the other five
  baselines, and on Office-Home beats Source-Only, Tent and EATA by small margins and ties the rest (14/3/1 Win/Tie/Loss).
* **One gradient step per batch** (the baselines' published setting, `results/ctta/cifar100c/default/`): on CIFAR-100-C
  SHOT-IM (32.66 %) and EATA (32.66 %) are not significantly different from SwarmCDA (Holm p = 0.560) at a third of its
  cost; Tent (34.57 %) stays significantly worse. SwarmCDA's CIFAR-100-C lead therefore depends on the matched budget.
  On Office-Home (`results/ctta/office_home/default/`) one-step Tent (41.78 %) and EATA (41.79 %) are not significantly
  different from SwarmCDA (41.78 %), so its matched-budget wins over them vanish, and one-step SHOT-IM (41.75 %) is
  0.03 points better (Holm p = 0.005). CIFAR-10-C was not re-run with one step.
* **Ablations:** the diversity term matters (entropy-only fitness is worse on both CIFAR benchmarks); the swarm beats
  fixed weights (by 0.91 points) and equal-budget random search (by 0.35 points) on CIFAR-10-C, but on CIFAR-100-C both
  beat it (fixed weights 32.00 %, which is also 0.66 points below one-step SHOT-IM and EATA); re-diversification has no
  measurable effect, even when triggered at every true domain boundary (oracle: -0.05 points, p = 0.339).

## Repository structure

```text
ST-AI-2026-A2-Group5-SwarmCDA/
├── README.md, CITATION.cff, LICENSE, requirements.txt
├── src/ctta/                      SwarmCDA-Online and the baselines
│   ├── swarm_online.py            online PSO, look-ahead fitness, shift detector, re-diversification
│   ├── methods.py                 Source-Only, BN-Adapt, Tent, SHOT-IM, EATA, CoTTA
│   ├── benchmarks.py              CIFAR-10-C / CIFAR-100-C / Office-Home streams, domain orders
│   └── runner.py                  matched budget, method registry, one run -> metrics
├── experiments/
│   ├── run_ctta.py                runs (method x domain order), one JSON log per run, finished runs skipped
│   ├── analyze_ctta.py            statistics, LaTeX tables, figures, number macros for the paper
│   ├── merge_results.py           merges the run notebooks' result zips into results/, reports coverage
│   ├── generate_swarm_pipeline_diagram.py   Fig. 2 (vector)
│   └── generate_prisma_diagram.py           Fig. 1 (PRISMA flow)
├── notebooks/
│   ├── runs/                      the 10 executed Kaggle notebooks that produced the CTTA logs (with their outputs)
│   ├── Run_On_Colab_GPU.ipynb, Run_On_Kaggle_GPU.ipynb, executed/   first submission (offline method)
├── results/
│   ├── ctta/<benchmark>/matched/  one JSON per (method, order): online error, BWT, latency, swarm traces
│   ├── ctta/<benchmark>/default/  Tent, SHOT-IM, EATA with one gradient step per batch (budget check)
│   ├── env_*.txt                  Python and package versions recorded by each run notebook
│   ├── ctta_latency/<benchmark>/  latency measured with one process alone on one GPU
│   └── office_home/, synthetic/, ...   first submission
├── report/
│   └── Group5_SwarmCDA_Paper.tex / .pdf, figures/, tables/
└── docs/
    └── COMPLEXITY.md              Big-O time and memory, budget accounting
```

## Reproduce

### Setup

```bash
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install git+https://github.com/RobustBench/robustbench.git   # CIFAR source models (pinned commit: see requirements.txt)
```

### 1. Smoke test (CPU, about a minute)

```bash
python experiments/run_ctta.py --benchmark synthetic --n-perms 6
python experiments/analyze_ctta.py --benchmarks synthetic --no-export
```

### 2. Data

* CIFAR-10-C (https://zenodo.org/records/2535967) and CIFAR-100-C (https://zenodo.org/records/3555552),
  extracted to `data/CIFAR-10-C/` and `data/CIFAR-100-C/`. The RobustBench source models are downloaded on first use.
* Office-Home (`OfficeHomeDataset_10072016`, folders `Art`, `Clipart`, `Product`, `Real World`): cache frozen ResNet-50 features once:
  ```bash
  python experiments/extract_features.py --dataset office_home \
      --data-root /path/to/OfficeHomeDataset_10072016 --cache-dir data/cache/office_home
  ```

### 3. Runs (GPU)

The paper's setting: 30 domain orders, 2,000 streamed images per corruption, matched budget.

```bash
for B in cifar10c cifar100c; do
  python experiments/run_ctta.py --benchmark $B --data-root data --n-perms 30 --n-stream 2000 --budget matched --suite all
done
python experiments/run_ctta.py --benchmark office_home --cache-dir data/cache/office_home --n-perms 30 --budget matched --suite all
# oracle diagnostic (CIFAR-100-C and Office-Home)
python experiments/run_ctta.py --benchmark cifar100c --data-root data --n-perms 30 --n-stream 2000 \
    --methods "Diag: Oracle re-div (true boundaries)"
python experiments/run_ctta.py --benchmark office_home --cache-dir data/cache/office_home --n-perms 30 \
    --methods "Diag: Oracle re-div (true boundaries)"
# budget check: Tent, SHOT-IM and EATA with ONE gradient step per batch (their published setting) -> results/ctta/<benchmark>/default
python experiments/run_ctta.py --benchmark cifar100c --data-root data --n-perms 30 --n-stream 2000 \
    --budget default --methods "Tent,SHOT-IM,EATA"
python experiments/run_ctta.py --benchmark office_home --cache-dir data/cache/office_home --n-perms 30 \
    --budget default --methods "Tent,SHOT-IM,EATA"
# design study on 4 extra validation corruptions (speckle noise, Gaussian blur, spatter, saturate), not in the 15 test corruptions
python experiments/run_ctta.py --benchmark cifar10c_val --data-root data --n-perms 5 --n-stream 2000 --suite tune
```

Office-Home has only 24 distinct domain orders; runs 24–29 repeat orders 0–5 with a new source/held-out split
and a newly trained source head. Every (method, order) run is its own file and finished runs are skipped, so runs can be split with
`--perms 10,11,12` and merged by copying the JSON files into one folder. Latency for the clean-latency
table is measured with `--output-dir results/ctta_latency/<benchmark>` and one process alone on the GPU.

The GPU runs were executed as ten self-contained Kaggle notebooks, kept with their outputs in
[`notebooks/runs/`](notebooks/runs/) (each carries the project code and downloads its data);
`notebooks/runs/make_run_notebooks.py` writes blank copies to `notebooks/runs/blank/`. The result zips are merged with

```bash
python experiments/merge_results.py results_*.zip      # --check: coverage report only
```

| Notebook | Runs |
|---|---|
| `cifar10c_orders10-14` … `cifar10c_orders25-29` | CIFAR-10-C, orders 10–29 (five orders each), all methods |
| `cifar100c_orders10-19` | CIFAR-100-C, orders 10–19, all methods |
| `cifar100c_orders20-29_and_office_home` | CIFAR-100-C, orders 20–29; Office-Home, all orders; Office-Home clean latency |
| `cifar_orders00-09_eata_cotta_random_search` | EATA, CoTTA and random search (final settings) on orders 0–9 of both CIFAR benchmarks; oracle diagnostic on CIFAR-100-C |
| `design_study_and_clean_latency` | Design study on the validation corruptions; clean latency on CIFAR-10-C and CIFAR-100-C |
| `budget_check_one_step_cifar100c`, `budget_check_one_step_office_home` | Tent, SHOT-IM, EATA with one gradient step per batch |

### 3b. Pre-submission revision runs (published settings, newer baselines, long streams, ImageNet-C)

| Review item | Code |
|---|---|
| Baselines at their published setting (1 step; EATA with SGD; CoTTA with 32 augmentations) | `--budget published` (`src/ctta/runner.py::published_optim`) |
| Newer baselines SAR (ICLR 2023) and RoTTA (CVPR 2023) | `src/ctta/methods.py::SAR`, `RoTTA` |
| Stability-aware fitness: next-batch scoring, prediction-stability penalty, anchor floor λ_A ≥ 0.5 | `SwarmCDA-S (stable fitness)` in `src/ctta/runner.py::VARIANTS` |
| Standard 10,000-image streams; gradual and recurring shifts | `--protocol full / gradual / recurring` (`src/ctta/benchmarks.py`) |
| ImageNet-C (ResNet-50, 5,000 images per corruption) | `--benchmark imagenetc`; data: `experiments/download_imagenetc.py` |
| ViT-B/16 backbone on ImageNet-C (LayerNorm adaptation; SAR's ViT optimizer setting) | `--benchmark imagenetc_vit` (`src/ctta/benchmarks.py::load_vit_b16`) |

```bash
python experiments/run_ctta.py --benchmark cifar100c --data-root data --n-perms 30 --budget published --suite revision
python experiments/run_ctta.py --benchmark cifar100c --data-root data --n-perms 30 --budget published --suite revision --protocol gradual
python experiments/analyze_revision.py          # report/tables/rev_*.tex, rev_numbers.tex
```

The Kaggle notebooks for these runs are in [`notebooks/revision/`](notebooks/revision/README.md).

**Note on the SwarmCDA-S logs.** In each SwarmCDA-S JSON log, `meta.swarm_config` shows the base configuration
(in-sample fitness, no anchor floor). The variant settings (next-batch scoring, stability term, λ_A ≥ 0.5) are
applied in `src/ctta/runner.py` (`VARIANTS`) when the method is built, as the logged anchor trace
(`gbest_trace_every10`, which stays at λ_A = 0.5) shows.

### 4. Tables, figures, paper

```bash
python experiments/analyze_ctta.py --benchmarks cifar10c,cifar100c,office_home --budget matched
python experiments/paper_figures.py              # Figs. 3-4 of the IEEE Access manuscript at print size
python experiments/generate_swarm_pipeline_diagram.py
python experiments/generate_prisma_diagram.py
cd report && latexmk -pdf Group5_SwarmCDA_Paper.tex        # or upload the .tex, figures/ and tables/ to Overleaf
```

## Reviewer requests and where they are addressed

| Reviewer request | Where |
|---|---|
| Source-Only, Tent, CoTTA, SHOT-IM, EATA (+ BN-Adapt) | `src/ctta/methods.py`; paper Section 4 |
| CIFAR-10-C / CIFAR-100-C 15-corruption streams, Office-Home | `src/ctta/benchmarks.py` |
| Matched compute | `src/ctta/runner.py::make_budget`; the `Fwd-eq./batch` column of the result tables |
| Online error, BWT / forgetting, latency, mean ± std over ≥ 10 orders | `src/ctta/runner.py::run_stream`; 30 orders per benchmark |
| Wilcoxon (p < 0.05) Win/Tie/Loss tables | `experiments/analyze_ctta.py` (Holm-corrected, bootstrap CI) |
| Ablations: entropy-only vs entropy + diversity fitness; static PSO vs re-diversification | `src/ctta/runner.py::ABLATIONS`; ablation tables |
| Vector diagram of the batch-wise update and re-diversification | `experiments/generate_swarm_pipeline_diagram.py` → `report/figures/fig3_swarm_pipeline.{pdf,svg}` |
| Formal Big-O time and memory | paper Section 3; `docs/COMPLEXITY.md` |
| Matched budget vs the baselines' published one-step setting | `--budget default` runs in `results/ctta/{cifar100c,office_home}/default/`; paper Tables "budget check" (`report/tables/ctta_onestep*.tex`) |

## Archive: offline SwarmCDA (first submission)

The first submission searched four loss weights (CORAL alignment, conditional entropy, marginal diversity,
forgetting regularization) offline, once per domain, with a residual adapter over a frozen ResNet-50.
Its code (`src/pso.py`, `src/swarm_cda.py`, `src/fitness.py`, `src/losses.py`, `src/baselines.py`,
`experiments/run_experiments.py`, `reproduce_all.py`), logs and notebooks are kept unchanged. The results below
belong to that method and protocol, not to the revised paper.

#### Reproduce: synthetic benchmark

This benchmark runs on CPU and is the quickest way to test the complete pipeline:

```bash
python reproduce_all.py --benchmark synthetic --runs 5 --particles 8 --iterations 5
```

#### Reproduce: Office-Home benchmark

The Office-Home images are not included in the repository. Download
`OfficeHomeDataset_10072016` and extract it so that `Art`, `Clipart`, `Product`,
and `Real World` are inside the same dataset folder.

First cache frozen ResNet-50 features:

```bash
python experiments/extract_features.py \
  --dataset office_home \
  --data-root /path/to/OfficeHomeDataset_10072016 \
  --cache-dir data/cache/office_home
```

Then run the main experiment and ablations:

```bash
python reproduce_all.py \
  --benchmark office_home \
  --cache-dir data/cache/office_home \
  --sequence "Art,Clipart,Product,Real World" \
  --runs 5 --particles 10 --iterations 6
```

The notebooks `notebooks/Run_On_Colab_GPU.ipynb` and `notebooks/Run_On_Kaggle_GPU.ipynb` provide Colab and Kaggle workflows. The repository
also contains merged 30-seed Office-Home results and the original per-session
files in `results/office_home/` and `results/office_home_parts/`.

### Experimental Setup

- Random seeds: 42–71 for Office-Home; 30 seeds in the main synthetic experiment
- Main Office-Home configuration: 10 particles, 6 PSO iterations
- Synthetic configuration: 8 particles, 5 PSO iterations
- Adaptation epochs: 6 short epochs and 12 final epochs
- Source pretraining: 25 epochs
- Main hardware: NVIDIA Tesla T4 GPU sessions for Office-Home
- Synthetic benchmark: CPU
- Search: from-scratch inertia-weighted PSO with velocity clamping
- Baselines: Source-Only, Sequential DANN, EcoTTA-Style, Fixed-Weight CDA,
  and equal-budget Random-Search CDA

### Main Results

#### Office-Home

Office-Home sequence: Art → Clipart → Product → Real World.

| Method | Online Accuracy | Final Average Accuracy | BWT |
|---|---:|---:|---:|
| Source-Only | 57.94% ± 0.84 | 62.32% ± 0.83 | 0.00 pp |
| Sequential DANN | 52.58% ± 1.89 | 58.00% ± 1.74 | -0.40 pp |
| EcoTTA-Style | 7.06% ± 1.93 | 10.47% ± 1.62 | -18.26 pp |
| Fixed-Weight CDA | 61.58% ± 2.02 | 63.05% ± 2.19 | -2.67 pp |
| Random-Search CDA | 62.69% ± 1.38 | 63.91% ± 1.69 | -2.63 pp |
| **SwarmCDA (ours)** | **62.83% ± 1.44** | **64.14% ± 1.58** | **-2.46 pp** |

SwarmCDA achieved the highest final average accuracy and significantly outperformed
fixed weights, source-only training, Sequential DANN, and the EcoTTA-style
baseline. It was statistically tied with equal-budget random search
(paired test, `p = 0.088`).

#### Synthetic Continual-Shift Stream

| Method | Online Accuracy | Final Average Accuracy | BWT |
|---|---:|---:|---:|
| Source-Only | 21.33% ± 3.16 | 40.98% ± 2.38 | 0.00 pp |
| Sequential DANN | 24.17% ± 3.60 | 43.33% ± 2.67 | +0.29 pp |
| EcoTTA-Style | 11.79% ± 5.45 | 26.06% ± 3.16 | -10.35 pp |
| Fixed-Weight CDA | 81.15% ± 11.56 | 85.01% ± 9.81 | -1.13 pp |
| Random-Search CDA | 82.76% ± 10.90 | 85.78% ± 9.07 | -1.71 pp |
| **SwarmCDA (ours)** | **82.24% ± 11.25** | **85.48% ± 9.14** | **-1.58 pp** |

Here, accuracy values report mean ± standard deviation over 30 seeds.

### Ablation Summary

The Office-Home ablation study showed that:

- Removing entropy minimization reduced final accuracy by about 13.3 points.
- Removing diversity maximization reduced final accuracy by about 23.8 points.
- Replacing PSO with fixed weights reduced final accuracy by 0.64 points.
- CORAL removal did not produce a statistically significant change.
- Removing forgetting regularization improved final accuracy by 1.42 points.

The label-free fitness had only moderate rank correlation with true accuracy
within a single search domain (`rho = 0.46`), while pooled fitness–accuracy
correlation across domains was higher (Pearson `r = 0.88`). This fitness reliability,
rather than PSO itself, is the main limitation identified for future work.

### Metrics

- **Online Accuracy:** mean accuracy across domains as adaptation proceeds
- **Final Average Accuracy:** average accuracy over all domains after the final
  domain has been processed
- **BWT (Backward Transfer):** change from initial to final performance on
  earlier domains

## AI Use Statement

We used two AI tools in this project: **Claude** (Anthropic) and **GitHub Copilot**.

- **Claude** was used to draft and edit the Office-Home section, the validation paragraph of the
  stability-aware fitness section, the figure captions, and parts of the Introduction and the
  Discussion and Limitations sections of the paper, and to check the statistical analysis and help
  debug code.
- **GitHub Copilot** was used to generate and complete code during the implementation, including the
  baselines and the analysis and figure scripts.

The group wrote the remaining text, designed and ran all experiments, and reviewed and
tested all AI-assisted text and code. We take full responsibility for the
code, results, and written content.

## License

The repository code, logs, and results are released under the MIT License.
CIFAR-10-C, CIFAR-100-C and Office-Home remain subject to their original dataset terms.

Then run the main experiment and ablations:

```bash
python reproduce_all.py \
  --benchmark office_home \
  --cache-dir data/cache/office_home \
  --sequence "Art,Clipart,Product,Real World" \
  --runs 5 --particles 10 --iterations 6
```

The notebooks `notebooks/Run_On_Colab_GPU.ipynb` and `notebooks/Run_On_Kaggle_GPU.ipynb` provide Colab and Kaggle workflows. The repository
also contains merged 30-seed Office-Home results and the original per-session
files in `results/office_home/` and `results/office_home_parts/`.

### Experimental Setup

- Random seeds: 42–71 for Office-Home; 30 seeds in the main synthetic experiment
- Main Office-Home configuration: 10 particles, 6 PSO iterations
- Synthetic configuration: 8 particles, 5 PSO iterations
- Adaptation epochs: 6 short epochs and 12 final epochs
- Source pretraining: 25 epochs
- Main hardware: NVIDIA Tesla T4 GPU sessions for Office-Home
- Synthetic benchmark: CPU
- Search: from-scratch inertia-weighted PSO with velocity clamping
- Baselines: Source-Only, Sequential DANN, EcoTTA-Style, Fixed-Weight CDA,
  and equal-budget Random-Search CDA

### Main Results

#### Office-Home

Office-Home sequence: Art → Clipart → Product → Real World.

| Method | Online Accuracy | Final Average Accuracy | BWT |
|---|---:|---:|---:|
| Source-Only | 57.94% ± 0.84 | 62.32% ± 0.83 | 0.00 pp |
| Sequential DANN | 52.58% ± 1.89 | 58.00% ± 1.74 | -0.40 pp |
| EcoTTA-Style | 7.06% ± 1.93 | 10.47% ± 1.62 | -18.26 pp |
| Fixed-Weight CDA | 61.58% ± 2.02 | 63.05% ± 2.19 | -2.67 pp |
| Random-Search CDA | 62.69% ± 1.38 | 63.91% ± 1.69 | -2.63 pp |
| **SwarmCDA (ours)** | **62.83% ± 1.44** | **64.14% ± 1.58** | **-2.46 pp** |

SwarmCDA achieved the highest final average accuracy and significantly outperformed
fixed weights, source-only training, Sequential DANN, and the EcoTTA-style
baseline. It was statistically tied with equal-budget random search
(paired test, `p = 0.088`).

#### Synthetic Continual-Shift Stream

| Method | Online Accuracy | Final Average Accuracy | BWT |
|---|---:|---:|---:|
| Source-Only | 21.33% ± 3.16 | 40.98% ± 2.38 | 0.00 pp |
| Sequential DANN | 24.17% ± 3.60 | 43.33% ± 2.67 | +0.29 pp |
| EcoTTA-Style | 11.79% ± 5.45 | 26.06% ± 3.16 | -10.35 pp |
| Fixed-Weight CDA | 81.15% ± 11.56 | 85.01% ± 9.81 | -1.13 pp |
| Random-Search CDA | 82.76% ± 10.90 | 85.78% ± 9.07 | -1.71 pp |
| **SwarmCDA (ours)** | **82.24% ± 11.25** | **85.48% ± 9.14** | **-1.58 pp** |

Here, accuracy values report mean ± standard deviation over 30 seeds.

### Ablation Summary

The Office-Home ablation study showed that:

- Removing entropy minimization reduced final accuracy by about 13.3 points.
- Removing diversity maximization reduced final accuracy by about 23.8 points.
- Replacing PSO with fixed weights reduced final accuracy by 0.64 points.
- CORAL removal did not produce a statistically significant change.
- Removing forgetting regularization improved final accuracy by 1.42 points.

The label-free fitness had only moderate rank correlation with true accuracy
within a single search domain (`rho = 0.46`), while pooled fitness–accuracy
correlation across domains was higher (Pearson `r = 0.88`). This fitness reliability,
rather than PSO itself, is the main limitation identified for future work.

### Metrics

- **Online Accuracy:** mean accuracy across domains as adaptation proceeds
- **Final Average Accuracy:** average accuracy over all domains after the final
  domain has been processed
- **BWT (Backward Transfer):** change from initial to final performance on
  earlier domains

## AI Use Statement

We used two AI tools in this project: **Claude** (Anthropic) and **GitHub Copilot**.

- **Claude** was used to draft and edit the Office-Home section, the validation paragraph of the
  stability-aware fitness section, the figure captions, and parts of the Introduction and the
  Discussion and Limitations sections of the paper, and to check the statistical analysis and help
  debug code.
- **GitHub Copilot** was used to generate and complete code during the implementation, including the
  baselines and the analysis and figure scripts.

The group wrote the remaining text, designed and ran all experiments, and reviewed and
tested all AI-assisted text and code. We take full responsibility for the
code, results, and written content.

## License

The repository code, logs, and results are released under the MIT License.
CIFAR-10-C, CIFAR-100-C and Office-Home remain subject to their original dataset terms.