"""Generate the PRISMA 2020 flow diagram (Fig. 1) from the Group-5 systematic review counts.

All counts come from the Group-5 PRISMA 2020 review (Scopus + IEEE Xplore, 2023-2026):
  Q1: Scopus 142, IEEE 94 | Q2: Scopus 56, IEEE 299 | Q3: Scopus 267, IEEE 271 | Q4: Scopus 154, IEEE 34
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

QUERIES = {"Q1": (142, 94), "Q2": (56, 299), "Q3": (267, 271), "Q4": (154, 34)}
# Records removed before screening, as reported in the Group-5 PRISMA review (Fig. 1 of the paper)
REMOVED = {"duplicates": 158, "outside 2023-2026": 242, "other document types": 12}
REMOVED_BEFORE_SCREENING = sum(REMOVED.values())  # 412
FULL_TEXT = 66
INCLUDED = 30


def box(ax, x, y, w, h, text, fc="#F4F7FB", ec="#2B4C7E", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                facecolor=fc, edgecolor=ec, linewidth=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6,
            fontweight="bold" if bold else "normal", color="#1B2430", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.5",
                                 linewidth=1.4, color="#2B4C7E"))


def main() -> None:
    scopus = sum(v[0] for v in QUERIES.values())
    ieee = sum(v[1] for v in QUERIES.values())
    identified = scopus + ieee
    screened = identified - REMOVED_BEFORE_SCREENING
    excluded_screen = screened - FULL_TEXT
    excluded_full = FULL_TEXT - INCLUDED
    assert identified == 1317 and screened == 905

    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    ax.set_xlim(0, 8.6)
    ax.set_ylim(0, 6.0)
    ax.axis("off")

    rows = {"Identification": 5.15, "Screening": 3.6, "Eligibility": 2.15, "Included": 0.7}
    for label, y in rows.items():
        ax.text(0.25, y, label.upper(), rotation=90, ha="center", va="center", fontsize=8.6,
                fontweight="bold", color="#2B4C7E")

    h = 0.95
    box(ax, 0.6, rows["Identification"] - h / 2, 4.0, h,
        f"Records identified from databases (n = {identified:,})\nScopus (n = {scopus}), IEEE Xplore (n = {ieee})", fc="#E8F1FA")
    box(ax, 5.05, rows["Identification"] - h / 2, 3.35, h,
        f"Removed before screening (n = {REMOVED_BEFORE_SCREENING})\n"
        f"duplicates {REMOVED['duplicates']}, outside 2023-2026 {REMOVED['outside 2023-2026']},\n"
        f"other document types {REMOVED['other document types']}", fc="#FCE8E6", ec="#B3261E")
    box(ax, 0.6, rows["Screening"] - 0.36, 4.0, 0.72, f"Records screened by title and abstract\n(n = {screened})")
    box(ax, 5.05, rows["Screening"] - 0.3, 3.35, 0.6, f"Excluded at screening (n = {excluded_screen})", fc="#FCE8E6", ec="#B3261E")
    box(ax, 0.6, rows["Eligibility"] - 0.36, 4.0, 0.72, f"Full-text reports assessed\nfor eligibility (n = {FULL_TEXT})")
    box(ax, 5.05, rows["Eligibility"] - 0.3, 3.35, 0.6, f"Excluded at full text (n = {excluded_full})", fc="#FCE8E6", ec="#B3261E")
    box(ax, 0.6, rows["Included"] - 0.38, 4.0, 0.76, f"Studies included in\nthe synthesis (n = {INCLUDED})", fc="#E6F4EA", ec="#1E7E34", bold=True)

    arrow(ax, 2.6, rows["Identification"] - h / 2 - 0.03, 2.6, rows["Screening"] + 0.39)
    arrow(ax, 2.6, rows["Screening"] - 0.39, 2.6, rows["Eligibility"] + 0.39)
    arrow(ax, 2.6, rows["Eligibility"] - 0.39, 2.6, rows["Included"] + 0.41)
    for y in (rows["Identification"], rows["Screening"], rows["Eligibility"]):
        arrow(ax, 4.63, y, 5.02, y)

    out = Path(__file__).resolve().parents[1] / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out / "fig1_prisma_flow.pdf")
    plt.savefig(out / "fig1_prisma_flow.svg")
    plt.savefig(out / "fig1_prisma_flow.png", dpi=220)
    plt.close()
    print(f"Saved PRISMA flow diagram to {out}")


if __name__ == "__main__":
    main()
