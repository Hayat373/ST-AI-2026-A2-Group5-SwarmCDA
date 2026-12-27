# Revision experiments (Kaggle notebooks)

The notebooks that produced the revision results: every baseline at its published setting, SAR and RoTTA, the
stability-aware variant SwarmCDA-S, standard 10,000-image streams, gradual and recurring shifts, and ImageNet-C
with ResNet-50 and ViT-B/16. Each one is self-contained (the project code is stored in it as a base64 zip), was
executed on Kaggle (2 x NVIDIA T4) and keeps the log of that run under every cell. Each run wrote one JSON log per
(method, domain order) to `results_<notebook>.zip`.

| Notebook | Experiments | Runs |
|---|---|---|
| `01_main_cifar10c_o00-04_cifar100c_o00-09` | Main comparison (published settings): CIFAR-10-C orders 0-4, CIFAR-100-C orders 0-9 | 85/85 |
| `02_main_cifar10c_o05-09_cifar100c_o10-19` | Main comparison: CIFAR-10-C orders 5-9, CIFAR-100-C orders 10-19 | 85/85 |
| `03_main_cifar100c_o20-29_cifar10c_o10-14` | Main comparison: CIFAR-100-C orders 20-29, CIFAR-10-C orders 10-14 | 85/85 |
| `04_main_cifar10c_o15-18_vit_imagenetc_o01` | Main comparison: CIFAR-10-C orders 15-18 (ViT order 1 skipped: download failed) | 28/36 |
| `05_main_cifar10c_o19-21_vit_imagenetc_o01` | Main comparison: CIFAR-10-C orders 19-21 (ViT order 1 skipped: download failed) | 21/29 |
| `06_main_cifar10c_o22-29` | Main comparison: CIFAR-10-C orders 22-29 | 56/56 |
| `07_long_cifar100c_o00-03` | 10,000-image streams, CIFAR-100-C, orders 0-3 | 44/44 |
| `08_long_cifar100c_o04-07` | 10,000-image streams, CIFAR-100-C, orders 4-7 | 44/44 |
| `09_long_cifar10c_o00_gradual_cifar100c_o00-01` | 10,000-image stream, CIFAR-10-C; gradual shift, CIFAR-100-C, orders 0-1 | 33/33 |
| `10_gradual_recurring_cifar100c_o02-03` | Gradual and recurring shifts, CIFAR-100-C, orders 2-3 | 44/44 |
| `11_imagenetc_r50_o00-02_recurring_cifar100c_o00-01` | ImageNet-C (ResNet-50), orders 0-2; recurring shift, CIFAR-100-C, orders 0-1 | 55/55 |
| `12_vit_imagenetc_o00_r50_o03-04_gradual_cifar100c_o04` | ImageNet-C (ViT-B/16 order 0, ResNet-50 orders 3-4); gradual shift, CIFAR-100-C, order 4 | 37/41 |
| `13_vit_imagenetc_o01` | ImageNet-C (ViT-B/16), order 1 | 8/8 |

Together they produce every log in `results/ctta/*/published/`. In the notebooks only the run identifiers were
renamed and the pre-run check cell (no output in run mode) was removed.

```bash
python experiments/merge_results.py results_*.zip    # copy the logs into results/
python experiments/analyze_revision.py               # report/tables/rev_*.tex, figures
```

To run the experiments again, `python notebooks/revision/make_revision_notebooks.py` writes blank notebooks with
the current code to `notebooks/revision/blank/` (same runs, regrouped into 12 notebooks).
