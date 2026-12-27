# IEEE Access manuscript (pre-submission revision)

| File | What it is |
|---|---|
| `main.tex` | The manuscript (IEEE Access template, `\documentclass{ieeeaccess}`) |
| `response_to_reviewers.tex` | Point-by-point response to the pre-submission review of 22 Dec 2026 |
| `tables/rev_*.tex` | Result tables, written by `experiments/analyze_revision.py` (copied here, `table` → `table*` for the wide ones) |
| `figures/` | Figures used by `main.tex` |
| `ieeeaccess.cls`, `spotcolor.sty`, `*.png`, `t1*.fd`, `t1-*.tfm/.pfb/.map` | Official IEEE Access LaTeX template (ACCESS_latex_template_20260513, ieeeaccess.ieee.org) |

## Compile on Overleaf

1. Overleaf → *New Project* → *Upload Project* → upload `overleaf_upload.zip` (this folder as a zip).
2. *Menu* → Compiler **pdfLaTeX**, main document **main.tex** → *Recompile*. It should compile with no errors.
3. *Share* → add `beakal.gizachew@aau.edu.et` with edit rights; send that link.

## Regenerate the tables

```
python experiments/analyze_revision.py
```
then copy `report/tables/rev_*.tex` here again (wide tables use `table*`; the method names
"Fixed weights (anchored IM)" and "SwarmCDA-S (stable fitness)" are shortened to "Fixed weights" and "SwarmCDA-S").
