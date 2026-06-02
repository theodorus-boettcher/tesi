"""
Generate comparison plots: SegFormer-B2 vs HRNet-W48+OCR
on the 13 comparable MVTec AD categories.

Output: analysis/figures/
"""

import json
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
EXP_DIR = ROOT / "tesi_experiments"
OUT_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)

# ── Color → exp_name mapping (from manifest.json) ──────────────────────────
with open(EXP_DIR / "manifest.json") as f:
    MANIFEST = json.load(f)

COLOR_TO_EXP = {color: info["exp_name"] for color, info in MANIFEST.items()}

# ── Categories to include in the comparison ─────────────────────────────────
# 13 categories where BOTH models have valid results
COMPARE_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "metal_nut", "pill", "screw", "tile",
    "transistor", "wood", "zipper",
]

# ── Load best-epoch metrics from metrics.csv ────────────────────────────────
def load_best_metrics(color: str) -> dict:
    results_path = EXP_DIR / color / "results.yaml"
    metrics_path = EXP_DIR / color / "metrics.csv"

    # Read best_epoch from results.yaml
    best_epoch = None
    with open(results_path) as f:
        for line in f:
            if line.startswith("best_epoch:"):
                best_epoch = int(line.split(":")[1].strip())
                break

    # Read that epoch's row from metrics.csv
    with open(metrics_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["epoch"]) == best_epoch:
                return {
                    "iou":       float(row["val_iou"]),
                    "dice":      float(row["val_dice"]),
                    "f1":        float(row["val_f1"]),
                    "precision": float(row["val_precision"]),
                    "recall":    float(row["val_recall"]),
                }
    raise ValueError(f"Best epoch {best_epoch} not found in {metrics_path}")


# ── Build results tables ────────────────────────────────────────────────────
segformer = {}
hrnet = {}

for color, exp_name in COLOR_TO_EXP.items():
    if exp_name.startswith("segformer_"):
        cat = exp_name[len("segformer_"):]
        if cat in COMPARE_CATEGORIES:
            segformer[cat] = load_best_metrics(color)
    elif exp_name.startswith("hrnet_ocr_"):
        cat = exp_name[len("hrnet_ocr_"):]
        if cat in COMPARE_CATEGORIES:
            hrnet[cat] = load_best_metrics(color)

# Verify all 13 categories loaded for both models
assert set(segformer.keys()) == set(COMPARE_CATEGORIES), f"Missing segformer: {set(COMPARE_CATEGORIES) - set(segformer.keys())}"
assert set(hrnet.keys())    == set(COMPARE_CATEGORIES), f"Missing hrnet: {set(COMPARE_CATEGORIES) - set(hrnet.keys())}"

print("Loaded metrics for all 13 comparable categories.")


# ── Style ───────────────────────────────────────────────────────────────────
SF_COLOR  = "#2166ac"   # blue  — SegFormer
HN_COLOR  = "#d6604d"   # red   — HRNet+OCR
GRID_COLOR = "#e0e0e0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Per-category IoU comparison (grouped bar chart)
# ═══════════════════════════════════════════════════════════════════════════
cats_sorted = sorted(COMPARE_CATEGORIES)
sf_iou = [segformer[c]["iou"] for c in cats_sorted]
hn_iou = [hrnet[c]["iou"]    for c in cats_sorted]

x = np.arange(len(cats_sorted))
w = 0.38

fig, ax = plt.subplots(figsize=(13, 5))
ax.bar(x - w/2, sf_iou, width=w, color=SF_COLOR, label="SegFormer-B2",   zorder=3)
ax.bar(x + w/2, hn_iou, width=w, color=HN_COLOR, label="HRNet-W48+OCR", zorder=3)

ax.set_xticks(x)
ax.set_xticklabels([c.replace("_", "\n") for c in cats_sorted], fontsize=9)
ax.set_ylabel("IoU (best validation epoch)")
ax.set_title("Per-Category IoU: SegFormer-B2 vs HRNet-W48+OCR", fontweight="bold", pad=12)
ax.set_ylim(0, 1.05)
ax.yaxis.grid(True, color=GRID_COLOR, zorder=0)
ax.set_axisbelow(True)
ax.legend(framealpha=0)

# Annotate bars with values
for i, (sf, hn) in enumerate(zip(sf_iou, hn_iou)):
    ax.text(x[i] - w/2, sf + 0.015, f"{sf:.2f}", ha="center", va="bottom", fontsize=7, color=SF_COLOR)
    ax.text(x[i] + w/2, hn + 0.015, f"{hn:.2f}", ha="center", va="bottom", fontsize=7, color=HN_COLOR)

# Draw "winner" markers
for i, (sf, hn) in enumerate(zip(sf_iou, hn_iou)):
    winner_x = x[i] - w/2 if sf >= hn else x[i] + w/2
    winner_y = max(sf, hn) + 0.055
    ax.text(winner_x, winner_y, "★", ha="center", va="bottom", fontsize=8,
            color=SF_COLOR if sf >= hn else HN_COLOR)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_iou_per_category.png", dpi=150, bbox_inches="tight")
print("Saved: fig1_iou_per_category.png")
plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — All metrics comparison (avg across 13 categories)
# ═══════════════════════════════════════════════════════════════════════════
metrics = ["iou", "dice", "precision", "recall", "f1"]
metric_labels = ["IoU", "Dice", "Precision", "Recall", "F1"]

sf_avg = [np.mean([segformer[c][m] for c in COMPARE_CATEGORIES]) for m in metrics]
hn_avg = [np.mean([hrnet[c][m]    for c in COMPARE_CATEGORIES]) for m in metrics]

x = np.arange(len(metrics))
w = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
bars_sf = ax.bar(x - w/2, sf_avg, width=w, color=SF_COLOR, label="SegFormer-B2",   zorder=3)
bars_hn = ax.bar(x + w/2, hn_avg, width=w, color=HN_COLOR, label="HRNet-W48+OCR", zorder=3)

ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylabel("Score (avg over 13 categories)")
ax.set_title("Overall Metric Comparison: SegFormer-B2 vs HRNet-W48+OCR", fontweight="bold", pad=12)
ax.set_ylim(0, 1.05)
ax.yaxis.grid(True, color=GRID_COLOR, zorder=0)
ax.set_axisbelow(True)
ax.legend(framealpha=0)

for bar in bars_sf:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}",
            ha="center", va="bottom", fontsize=9, color=SF_COLOR, fontweight="bold")
for bar in bars_hn:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}",
            ha="center", va="bottom", fontsize=9, color=HN_COLOR, fontweight="bold")

fig.tight_layout()
fig.savefig(OUT_DIR / "fig2_overall_metrics.png", dpi=150, bbox_inches="tight")
print("Saved: fig2_overall_metrics.png")
plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — IoU delta: SegFormer − HRNet per category
# ═══════════════════════════════════════════════════════════════════════════
cats_sorted_delta = sorted(COMPARE_CATEGORIES,
                           key=lambda c: segformer[c]["iou"] - hrnet[c]["iou"])
deltas = [segformer[c]["iou"] - hrnet[c]["iou"] for c in cats_sorted_delta]
colors_bar = [SF_COLOR if d >= 0 else HN_COLOR for d in deltas]

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(range(len(cats_sorted_delta)), deltas, color=colors_bar, zorder=3)
ax.set_yticks(range(len(cats_sorted_delta)))
ax.set_yticklabels(cats_sorted_delta)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("ΔIoU  (SegFormer − HRNet+OCR)")
ax.set_title("IoU Advantage per Category", fontweight="bold", pad=12)
ax.xaxis.grid(True, color=GRID_COLOR, zorder=0)
ax.set_axisbelow(True)

sf_patch = mpatches.Patch(color=SF_COLOR, label="SegFormer wins")
hn_patch = mpatches.Patch(color=HN_COLOR, label="HRNet+OCR wins")
ax.legend(handles=[sf_patch, hn_patch], framealpha=0)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig3_iou_delta.png", dpi=150, bbox_inches="tight")
print("Saved: fig3_iou_delta.png")
plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Heatmap of all metrics × all categories
# ═══════════════════════════════════════════════════════════════════════════
cats_by_sf_iou = sorted(COMPARE_CATEGORIES, key=lambda c: segformer[c]["iou"], reverse=True)
metric_keys = ["iou", "dice", "precision", "recall"]
metric_display = ["IoU", "Dice", "Precision", "Recall"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

for ax, model_data, model_name, cmap in [
    (axes[0], segformer, "SegFormer-B2",   "Blues"),
    (axes[1], hrnet,     "HRNet-W48+OCR",  "Reds"),
]:
    matrix = np.array([[model_data[c][m] for m in metric_keys] for c in cats_by_sf_iou])
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(metric_display)))
    ax.set_xticklabels(metric_display)
    ax.set_yticks(range(len(cats_by_sf_iou)))
    ax.set_yticklabels(cats_by_sf_iou)
    ax.set_title(model_name, fontweight="bold")
    for i, c in enumerate(cats_by_sf_iou):
        for j, m in enumerate(metric_keys):
            val = model_data[c][m]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if val > 0.6 else "black")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)

fig.suptitle("Metric Heatmap: All Categories × All Metrics", fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig4_heatmap.png", dpi=150, bbox_inches="tight")
print("Saved: fig4_heatmap.png")
plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Training curves: SegFormer vs HRNet+OCR for bottle & grid
#            (best and worst categories — representative cases)
# ═══════════════════════════════════════════════════════════════════════════
def load_curves(exp_name: str):
    """Return lists of (epochs, val_iou) from metrics.csv."""
    color = next(c for c, e in COLOR_TO_EXP.items() if e == exp_name)
    epochs, ious = [], []
    with open(EXP_DIR / color / "metrics.csv", newline="") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            ious.append(float(row["val_iou"]))
    return epochs, ious

showcase = [
    ("bottle", "Best case (Bottle)"),
    ("grid",   "Hardest case (Grid)"),
    ("screw",  "Challenging case (Screw)"),
]

fig, axes = plt.subplots(1, len(showcase), figsize=(14, 4), sharey=False)
for ax, (cat, title) in zip(axes, showcase):
    sf_e, sf_i = load_curves(f"segformer_{cat}")
    hn_e, hn_i = load_curves(f"hrnet_ocr_{cat}")
    ax.plot(sf_e, sf_i, color=SF_COLOR, linewidth=1.5, label="SegFormer-B2")
    ax.plot(hn_e, hn_i, color=HN_COLOR, linewidth=1.5, label="HRNet-W48+OCR")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation IoU")
    ax.set_ylim(0, 1.0)
    ax.yaxis.grid(True, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(framealpha=0, fontsize=8)

fig.suptitle("Validation IoU Training Curves — Representative Categories", fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig5_training_curves.png", dpi=150, bbox_inches="tight")
print("Saved: fig5_training_curves.png")
plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# Print summary table
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print(f"{'Category':<15} {'SF IoU':>7} {'SF Dice':>7} {'SF F1':>7} | {'HN IoU':>7} {'HN Dice':>7} {'HN F1':>7} | {'dIoU':>7}")
print("-"*80)
for cat in sorted(COMPARE_CATEGORIES):
    sf = segformer[cat]
    hn = hrnet[cat]
    delta = sf["iou"] - hn["iou"]
    winner = "SF *" if delta > 0 else "HN *"
    print(f"{cat:<15} {sf['iou']:>7.4f} {sf['dice']:>7.4f} {sf['f1']:>7.4f} | "
          f"{hn['iou']:>7.4f} {hn['dice']:>7.4f} {hn['f1']:>7.4f} | {delta:>+7.4f}  {winner}")

print("-"*80)
sf_means = {m: np.mean([segformer[c][m] for c in COMPARE_CATEGORIES]) for m in metrics}
hn_means = {m: np.mean([hrnet[c][m]    for c in COMPARE_CATEGORIES]) for m in metrics}
delta_mean = sf_means["iou"] - hn_means["iou"]
print(f"{'MEAN':<15} {sf_means['iou']:>7.4f} {sf_means['dice']:>7.4f} {sf_means['f1']:>7.4f} | "
      f"{hn_means['iou']:>7.4f} {hn_means['dice']:>7.4f} {hn_means['f1']:>7.4f} | {delta_mean:>+7.4f}")
print("="*80)
print(f"\nSegFormer wins: {sum(1 for c in COMPARE_CATEGORIES if segformer[c]['iou'] > hrnet[c]['iou'])}/13 categories")
print(f"HRNet+OCR wins: {sum(1 for c in COMPARE_CATEGORIES if hrnet[c]['iou'] > segformer[c]['iou'])}/13 categories")
