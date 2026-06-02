"""
Generate all comparison plots: SegFormer-B2 vs HRNet-W48+OCR
Run from the project root: py analysis/plot_all.py
"""

import json, csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import numpy as np

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).parent.parent
EXP_DIR = ROOT / "tesi_experiments"
OUT_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)

# ── Manifest ────────────────────────────────────────────────────────────────
with open(EXP_DIR / "manifest.json") as f:
    MANIFEST = json.load(f)
COLOR_TO_EXP = {c: info["exp_name"] for c, info in MANIFEST.items()}

# ── 13 comparable categories ─────────────────────────────────────────────────
CATS = [
    "bottle","cable","capsule","carpet","grid",
    "hazelnut","metal_nut","pill","screw","tile",
    "transistor","wood","zipper",
]

# ── Style ────────────────────────────────────────────────────────────────────
SF_C  = "#2166ac"
HN_C  = "#d6604d"
GRID_C = "#e8e8e8"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size":   10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ── Helpers ──────────────────────────────────────────────────────────────────
def color_for(exp_name):
    return next(c for c, e in COLOR_TO_EXP.items() if e == exp_name)

def load_results(color):
    d = {}
    with open(EXP_DIR / color / "results.yaml") as f:
        for line in f:
            k, _, v = line.partition(":")
            d[k.strip()] = v.strip()
    d["best_epoch"]        = int(d["best_epoch"])
    d["final_epoch"]       = int(d["final_epoch"])
    d["total_time_seconds"]= float(d["total_time_seconds"])
    d["early_stopped"]     = d["early_stopped"].lower() == "true"
    return d

def load_config(color):
    d = {}
    with open(EXP_DIR / color / "config.txt") as f:
        for line in f:
            if ":" in line and not line.startswith("=") and not line.startswith("Config"):
                k, _, v = line.partition(":")
                d[k.strip()] = v.strip()
    return d

def load_curves(color):
    epochs, train_loss, val_loss, val_iou, val_prec, val_rec = [], [], [], [], [], []
    with open(EXP_DIR / color / "metrics.csv", newline="") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            val_iou.append(float(row["val_iou"]))
            val_prec.append(float(row["val_precision"]))
            val_rec.append(float(row["val_recall"]))
    return dict(epoch=epochs, train_loss=train_loss, val_loss=val_loss,
                val_iou=val_iou, val_prec=val_prec, val_rec=val_rec)

def best_row(color):
    r   = load_results(color)
    be  = r["best_epoch"]
    with open(EXP_DIR / color / "metrics.csv", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["epoch"]) == be:
                return {k: float(v) for k, v in row.items() if k != "epoch"}, r
    raise ValueError(color)

# ── Build data dicts ─────────────────────────────────────────────────────────
sf, hn = {}, {}      # cat -> {iou, dice, f1, precision, recall}
sf_r, hn_r = {}, {}  # cat -> results.yaml dict
sf_cfg, hn_cfg = {}, {}
sf_curves, hn_curves = {}, {}

for color, exp in COLOR_TO_EXP.items():
    if exp.startswith("segformer_"):
        cat = exp[len("segformer_"):]
        if cat not in CATS: continue
        m, r = best_row(color)
        sf[cat]        = {"iou": m["val_iou"], "dice": m["val_dice"],
                          "f1": m["val_f1"], "precision": m["val_precision"],
                          "recall": m["val_recall"]}
        sf_r[cat]      = r
        sf_cfg[cat]    = load_config(color)
        sf_curves[cat] = load_curves(color)
    elif exp.startswith("hrnet_ocr_"):
        cat = exp[len("hrnet_ocr_"):]
        if cat not in CATS: continue
        m, r = best_row(color)
        hn[cat]        = {"iou": m["val_iou"], "dice": m["val_dice"],
                          "f1": m["val_f1"], "precision": m["val_precision"],
                          "recall": m["val_recall"]}
        hn_r[cat]      = r
        hn_cfg[cat]    = load_config(color)
        hn_curves[cat] = load_curves(color)

print(f"Loaded {len(sf)} segformer / {len(hn)} hrnet experiments")
METRICS = ["iou","dice","precision","recall","f1"]

# ═══════════════════════════════════════════════════════════════════════════
# FIG 1 — Per-category IoU (grouped bar, sorted by SF IoU desc)
# ═══════════════════════════════════════════════════════════════════════════
cats_by_sf = sorted(CATS, key=lambda c: sf[c]["iou"], reverse=True)
x = np.arange(len(cats_by_sf)); w = 0.38
fig, ax = plt.subplots(figsize=(13, 5))
ax.bar(x-w/2, [sf[c]["iou"] for c in cats_by_sf], w, color=SF_C, label="SegFormer-B2",  zorder=3)
ax.bar(x+w/2, [hn[c]["iou"] for c in cats_by_sf], w, color=HN_C, label="HRNet-W48+OCR",zorder=3)
ax.set_xticks(x); ax.set_xticklabels([c.replace("_","\n") for c in cats_by_sf], fontsize=8.5)
ax.set_ylabel("IoU"); ax.set_ylim(0,1.08)
ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
ax.set_title("Per-Category IoU — SegFormer-B2 vs HRNet-W48+OCR", fontweight="bold", pad=10)
ax.legend(framealpha=0)
for i,(c) in enumerate(cats_by_sf):
    sf_v, hn_v = sf[c]["iou"], hn[c]["iou"]
    ax.text(x[i]-w/2, sf_v+0.012, f"{sf_v:.2f}", ha="center", va="bottom", fontsize=7, color=SF_C)
    ax.text(x[i]+w/2, hn_v+0.012, f"{hn_v:.2f}", ha="center", va="bottom", fontsize=7, color=HN_C)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig01_iou_per_category.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig01 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 2 — Overall metrics bar chart (avg across 13 cats)
# ═══════════════════════════════════════════════════════════════════════════
x = np.arange(len(METRICS)); w = 0.35
sf_avg = [np.mean([sf[c][m] for c in CATS]) for m in METRICS]
hn_avg = [np.mean([hn[c][m] for c in CATS]) for m in METRICS]
fig, ax = plt.subplots(figsize=(8,5))
b1 = ax.bar(x-w/2, sf_avg, w, color=SF_C, label="SegFormer-B2",  zorder=3)
b2 = ax.bar(x+w/2, hn_avg, w, color=HN_C, label="HRNet-W48+OCR",zorder=3)
ax.set_xticks(x); ax.set_xticklabels(["IoU","Dice","Precision","Recall","F1"])
ax.set_ylabel("Score (avg over 13 categories)"); ax.set_ylim(0,1.05)
ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
ax.set_title("Overall Metric Comparison (mean ± per category)", fontweight="bold", pad=10)
ax.legend(framealpha=0)
for bar,avg in zip(b1, sf_avg):
    ax.text(bar.get_x()+bar.get_width()/2, avg+0.01, f"{avg:.3f}",
            ha="center", va="bottom", fontsize=9, color=SF_C, fontweight="bold")
for bar,avg in zip(b2, hn_avg):
    ax.text(bar.get_x()+bar.get_width()/2, avg+0.01, f"{avg:.3f}",
            ha="center", va="bottom", fontsize=9, color=HN_C, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR/"fig02_overall_metrics.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig02 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 3 — IoU delta (SF - HN) horizontal bar
# ═══════════════════════════════════════════════════════════════════════════
cats_d = sorted(CATS, key=lambda c: sf[c]["iou"]-hn[c]["iou"])
deltas = [sf[c]["iou"]-hn[c]["iou"] for c in cats_d]
colors = [SF_C if d>=0 else HN_C for d in deltas]
fig, ax = plt.subplots(figsize=(8,5))
ax.barh(range(len(cats_d)), deltas, color=colors, zorder=3)
ax.set_yticks(range(len(cats_d))); ax.set_yticklabels(cats_d)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("IoU Advantage (SegFormer - HRNet+OCR)")
ax.set_title("Per-Category IoU Advantage", fontweight="bold", pad=10)
ax.xaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
ax.legend(handles=[mpatches.Patch(color=SF_C, label="SegFormer wins"),
                   mpatches.Patch(color=HN_C, label="HRNet+OCR wins")], framealpha=0)
for i,d in enumerate(deltas):
    ax.text(d + (0.004 if d>=0 else -0.004), i, f"{d:+.3f}",
            va="center", ha="left" if d>=0 else "right", fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig03_iou_delta.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig03 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 4 — Metric heatmap (both models)
# ═══════════════════════════════════════════════════════════════════════════
cats_h = sorted(CATS, key=lambda c: sf[c]["iou"], reverse=True)
mk = ["iou","dice","precision","recall"]; md = ["IoU","Dice","Precision","Recall"]
fig, axes = plt.subplots(1,2,figsize=(13,5),sharey=False)
for ax,(model_data,mname,cmap) in zip(axes,[
        (sf,"SegFormer-B2","Blues"),(hn,"HRNet-W48+OCR","Reds")]):
    M = np.array([[model_data[c][m] for m in mk] for c in cats_h])
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(md))); ax.set_xticklabels(md)
    ax.set_yticks(range(len(cats_h))); ax.set_yticklabels(cats_h)
    ax.set_title(mname, fontweight="bold")
    for i,c in enumerate(cats_h):
        for j,m in enumerate(mk):
            v = model_data[c][m]
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",
                    fontsize=8.5, color="white" if v>0.6 else "black")
    plt.colorbar(im,ax=ax,fraction=0.03,pad=0.04)
fig.suptitle("Metric Heatmap — All Categories", fontweight="bold",y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig04_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig04 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 5 — Training loss curves (train_loss per epoch, 4 representative cats)
# ═══════════════════════════════════════════════════════════════════════════
showcase5 = ["bottle","grid","screw","pill"]
fig, axes = plt.subplots(1,4,figsize=(15,4),sharey=False)
for ax, cat in zip(axes, showcase5):
    sf_c = sf_curves[cat]; hn_c = hn_curves[cat]
    ax.plot(sf_c["epoch"], sf_c["train_loss"], color=SF_C, lw=1.5, label="SegFormer-B2")
    ax.plot(hn_c["epoch"], hn_c["train_loss"], color=HN_C, lw=1.5, label="HRNet-W48+OCR")
    ax.set_title(cat.replace("_"," ").title(), fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Train Loss")
    ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
    ax.legend(framealpha=0, fontsize=7)
fig.suptitle("Training Loss Convergence — Representative Categories", fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR/"fig05_train_loss_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig05 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 6 — Train vs Val loss (overfitting analysis, 3 cats)
# ═══════════════════════════════════════════════════════════════════════════
showcase6 = [("bottle","Best case"),("grid","Hardest case"),("pill","Typical case")]
fig, axes = plt.subplots(2,3,figsize=(14,7))
for col,(cat,title) in enumerate(showcase6):
    for row,(model_curves,mname,mc) in enumerate([(sf_curves,"SegFormer-B2",SF_C),(hn_curves,"HRNet-W48+OCR",HN_C)]):
        ax = axes[row,col]
        c = model_curves[cat]
        ax.plot(c["epoch"], c["train_loss"], color=mc, lw=1.5, label="Train loss")
        ax.plot(c["epoch"], c["val_loss"],   color=mc, lw=1.5, ls="--", alpha=0.7, label="Val loss")
        be = sf_r[cat]["best_epoch"] if mc==SF_C else hn_r[cat]["best_epoch"]
        ax.axvline(be, color="gray", lw=0.8, ls=":", label=f"Best epoch ({be})")
        ax.set_title(f"{mname}\n{title} ({cat})", fontweight="bold", fontsize=8.5)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
        ax.legend(framealpha=0, fontsize=7)
fig.suptitle("Train vs Validation Loss — Overfitting Analysis", fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig06_train_vs_val_loss.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig06 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 7 — Val IoU learning curves — small multiples (all 13 cats)
# ═══════════════════════════════════════════════════════════════════════════
ncols=4; nrows=4
fig, axes = plt.subplots(nrows,ncols,figsize=(15,12))
axes_flat = axes.flatten()
for i,cat in enumerate(sorted(CATS)):
    ax = axes_flat[i]
    sf_c = sf_curves[cat]; hn_c = hn_curves[cat]
    ax.plot(sf_c["epoch"], sf_c["val_iou"], color=SF_C, lw=1.2, label="SegFormer")
    ax.plot(hn_c["epoch"], hn_c["val_iou"], color=HN_C, lw=1.2, label="HRNet+OCR")
    ax.axhline(sf[cat]["iou"], color=SF_C, lw=0.6, ls="--", alpha=0.5)
    ax.axhline(hn[cat]["iou"], color=HN_C, lw=0.6, ls="--", alpha=0.5)
    ax.set_title(cat.replace("_"," "), fontweight="bold", fontsize=9)
    ax.set_ylim(0,1.0); ax.set_xlabel("Epoch", fontsize=7); ax.set_ylabel("Val IoU", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
    if i==0: ax.legend(framealpha=0, fontsize=7)
# hide extra subplots
for j in range(len(CATS), nrows*ncols):
    axes_flat[j].set_visible(False)
fig.suptitle("Validation IoU Learning Curves — All 13 Categories", fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig07_learning_curves_all.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig07 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 8 — Convergence speed: best_epoch per category
# ═══════════════════════════════════════════════════════════════════════════
cats_s = sorted(CATS, key=lambda c: sf_r[c]["best_epoch"], reverse=True)
x = np.arange(len(cats_s)); w=0.38
sf_be = [sf_r[c]["best_epoch"] for c in cats_s]
hn_be = [hn_r[c]["best_epoch"] for c in cats_s]
fig, ax = plt.subplots(figsize=(12,5))
ax.bar(x-w/2, sf_be, w, color=SF_C, label="SegFormer-B2",  zorder=3)
ax.bar(x+w/2, hn_be, w, color=HN_C, label="HRNet-W48+OCR",zorder=3)
ax.set_xticks(x); ax.set_xticklabels([c.replace("_","\n") for c in cats_s], fontsize=8.5)
ax.set_ylabel("Epoch at best validation IoU")
ax.set_title("Convergence Speed — Epoch at Best Performance", fontweight="bold", pad=10)
ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
ax.legend(framealpha=0)
for i,(sv,hv) in enumerate(zip(sf_be,hn_be)):
    ax.text(x[i]-w/2, sv+0.5, str(sv), ha="center", va="bottom", fontsize=8, color=SF_C)
    ax.text(x[i]+w/2, hv+0.5, str(hv), ha="center", va="bottom", fontsize=8, color=HN_C)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig08_convergence_speed.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig08 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 9 — Training time per category
# ═══════════════════════════════════════════════════════════════════════════
cats_t = sorted(CATS, key=lambda c: sf_r[c]["total_time_seconds"]+hn_r[c]["total_time_seconds"], reverse=True)
sf_t = [sf_r[c]["total_time_seconds"]/60 for c in cats_t]
hn_t = [hn_r[c]["total_time_seconds"]/60 for c in cats_t]
x = np.arange(len(cats_t)); w=0.38
fig, ax = plt.subplots(figsize=(12,5))
ax.bar(x-w/2, sf_t, w, color=SF_C, label="SegFormer-B2",  zorder=3)
ax.bar(x+w/2, hn_t, w, color=HN_C, label="HRNet-W48+OCR",zorder=3)
ax.set_xticks(x); ax.set_xticklabels([c.replace("_","\n") for c in cats_t], fontsize=8.5)
ax.set_ylabel("Training time (minutes)")
ax.set_title("Training Time per Category", fontweight="bold", pad=10)
ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
ax.legend(framealpha=0)
# Totals annotation
sf_total = sum(sf_r[c]["total_time_seconds"] for c in CATS)/60
hn_total = sum(hn_r[c]["total_time_seconds"] for c in CATS)/60
ax.text(0.98, 0.97, f"Total: SF={sf_total:.0f} min  |  HN={hn_total:.0f} min",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"))
fig.tight_layout()
fig.savefig(OUT_DIR/"fig09_training_time.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig09 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 10 — Early stopping: epochs used vs max (wasted epochs)
# ═══════════════════════════════════════════════════════════════════════════
cats_e = sorted(CATS, key=lambda c: hn_r[c]["final_epoch"])
x = np.arange(len(cats_e)); w=0.38
max_ep = 100
sf_used = [sf_r[c]["final_epoch"] for c in cats_e]
hn_used = [hn_r[c]["final_epoch"] for c in cats_e]
sf_wasted = [max_ep - v for v in sf_used]
hn_wasted = [max_ep - v for v in hn_used]
fig, ax = plt.subplots(figsize=(12,5))
ax.bar(x-w/2, [sf_r[c]["best_epoch"] for c in cats_e], w, color=SF_C, label="SegFormer — epochs to best", zorder=3)
ax.bar(x-w/2, [sf_r[c]["final_epoch"]-sf_r[c]["best_epoch"] for c in cats_e], w,
       bottom=[sf_r[c]["best_epoch"] for c in cats_e],
       color=SF_C, alpha=0.25, label="SegFormer — patience epochs", zorder=3)
ax.bar(x+w/2, [hn_r[c]["best_epoch"] for c in cats_e], w, color=HN_C, label="HRNet+OCR — epochs to best", zorder=3)
ax.bar(x+w/2, [hn_r[c]["final_epoch"]-hn_r[c]["best_epoch"] for c in cats_e], w,
       bottom=[hn_r[c]["best_epoch"] for c in cats_e],
       color=HN_C, alpha=0.25, label="HRNet+OCR — patience epochs", zorder=3)
ax.axhline(max_ep, color="gray", lw=0.8, ls="--", label="Max epochs (100)")
ax.set_xticks(x); ax.set_xticklabels([c.replace("_","\n") for c in cats_e], fontsize=8.5)
ax.set_ylabel("Epochs"); ax.set_ylim(0,115)
ax.set_title("Epochs to Best vs Early Stopping Patience Used", fontweight="bold", pad=10)
ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
ax.legend(framealpha=0, fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig10_early_stopping.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig10 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 11 — Precision vs Recall scatter
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8,7))
for cat in CATS:
    sf_p, sf_r_val = sf[cat]["precision"], sf[cat]["recall"]
    hn_p, hn_r_val = hn[cat]["precision"], hn[cat]["recall"]
    ax.scatter(sf_r_val, sf_p, color=SF_C, s=80, zorder=4, marker="o")
    ax.scatter(hn_r_val, hn_p, color=HN_C, s=80, zorder=4, marker="s")
    # connect same category with a thin line
    ax.plot([sf_r_val, hn_r_val],[sf_p, hn_p], color="gray", lw=0.6, alpha=0.4, zorder=2)
    # label the SegFormer point
    ax.annotate(cat.replace("_","\n"), (sf_r_val, sf_p),
                textcoords="offset points", xytext=(5,3), fontsize=6.5, color="#444444")
# iso-F1 curves
for f1_val in [0.4,0.5,0.6,0.7,0.8,0.9]:
    r_pts = np.linspace(0.01,1,200)
    p_pts = f1_val*r_pts/(2*r_pts - f1_val)
    mask = (p_pts>0)&(p_pts<=1)
    ax.plot(r_pts[mask], p_pts[mask], color="#cccccc", lw=0.8, ls="--", zorder=1)
    ax.text(r_pts[mask][-1]+0.01, p_pts[mask][-1], f"F1={f1_val}", fontsize=6.5, color="#aaaaaa")
ax.set_xlim(0,1.05); ax.set_ylim(0,1.05)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision vs Recall — Each Point is One Category\n(circles=SegFormer, squares=HRNet+OCR; lines connect same category)",
             fontweight="bold", pad=10)
ax.legend(handles=[mpatches.Patch(color=SF_C,label="SegFormer-B2"),
                   mpatches.Patch(color=HN_C,label="HRNet-W48+OCR")], framealpha=0)
ax.xaxis.grid(True, color=GRID_C, zorder=0)
ax.yaxis.grid(True, color=GRID_C, zorder=0)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig11_precision_recall_scatter.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig11 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 12 — Radar / spider chart
# ═══════════════════════════════════════════════════════════════════════════
from matplotlib.patches import FancyArrowPatch
radar_metrics = ["IoU","Dice","Precision","Recall","F1"]
radar_keys    = ["iou","dice","precision","recall","f1"]
sf_vals = [np.mean([sf[c][m] for c in CATS]) for m in radar_keys]
hn_vals = [np.mean([hn[c][m] for c in CATS]) for m in radar_keys]

N = len(radar_metrics)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]  # close
sf_vals_r = sf_vals + sf_vals[:1]
hn_vals_r = hn_vals + hn_vals[:1]

fig, ax = plt.subplots(figsize=(6,6), subplot_kw=dict(polar=True))
ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
ax.set_thetagrids(np.degrees(angles[:-1]), radar_metrics, fontsize=11)
ax.set_ylim(0,1)
ax.set_yticks([0.2,0.4,0.6,0.8,1.0])
ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], fontsize=7, color="gray")
ax.yaxis.grid(True, color=GRID_C)
ax.xaxis.grid(True, color=GRID_C)
ax.plot(angles, sf_vals_r, color=SF_C, lw=2, label="SegFormer-B2")
ax.fill(angles, sf_vals_r, color=SF_C, alpha=0.15)
ax.plot(angles, hn_vals_r, color=HN_C, lw=2, label="HRNet-W48+OCR")
ax.fill(angles, hn_vals_r, color=HN_C, alpha=0.15)
ax.set_title("Model Profile — Mean Metrics (13 categories)", fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.3,1.15), framealpha=0)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig12_radar.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig12 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 13 — IoU distribution box plot
# ═══════════════════════════════════════════════════════════════════════════
sf_ious = [sf[c]["iou"] for c in CATS]
hn_ious = [hn[c]["iou"] for c in CATS]
fig, ax = plt.subplots(figsize=(6,6))
bp = ax.boxplot([sf_ious, hn_ious], labels=["SegFormer-B2","HRNet-W48+OCR"],
                patch_artist=True, widths=0.4,
                medianprops=dict(color="white", lw=2),
                whiskerprops=dict(lw=1.5), capprops=dict(lw=1.5))
bp["boxes"][0].set_facecolor(SF_C); bp["boxes"][0].set_alpha(0.75)
bp["boxes"][1].set_facecolor(HN_C); bp["boxes"][1].set_alpha(0.75)
# overlay individual points with jitter
rng = np.random.default_rng(42)
for vals, x_pos, col in [(sf_ious,1,SF_C),(hn_ious,2,HN_C)]:
    jitter = rng.uniform(-0.08, 0.08, len(vals))
    ax.scatter(x_pos + jitter, vals, color=col, s=40, zorder=4, alpha=0.8)
ax.set_ylabel("IoU"); ax.set_ylim(0,1.05)
ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
ax.set_title("IoU Distribution Across 13 Categories", fontweight="bold", pad=10)
# annotate mean
for vals, x_pos in [(sf_ious,1),(hn_ious,2)]:
    m = np.mean(vals)
    ax.text(x_pos+0.25, m, f"mean={m:.3f}", va="center", fontsize=9, color="black")
fig.tight_layout()
fig.savefig(OUT_DIR/"fig13_iou_boxplot.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig13 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 14 — Dataset size vs IoU scatter
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8,6))
for cat in CATS:
    n_train_sf = int(sf_cfg[cat].get("train_samples","0"))
    n_train_hn = int(hn_cfg[cat].get("train_samples","0"))
    ax.scatter(n_train_sf, sf[cat]["iou"], color=SF_C, s=80, marker="o", zorder=4)
    ax.scatter(n_train_hn, hn[cat]["iou"], color=HN_C, s=80, marker="s", zorder=4)
    ax.annotate(cat, (n_train_sf, sf[cat]["iou"]),
                textcoords="offset points", xytext=(5,3), fontsize=7, color=SF_C)
# trend lines
all_x_sf = [int(sf_cfg[c].get("train_samples","0")) for c in CATS]
all_y_sf = [sf[c]["iou"] for c in CATS]
all_x_hn = [int(hn_cfg[c].get("train_samples","0")) for c in CATS]
all_y_hn = [hn[c]["iou"] for c in CATS]
for xs, ys, col in [(all_x_sf,all_y_sf,SF_C),(all_x_hn,all_y_hn,HN_C)]:
    z = np.polyfit(xs, ys, 1)
    p = np.poly1d(z)
    xr = np.linspace(min(xs)-2, max(xs)+2, 100)
    ax.plot(xr, p(xr), color=col, lw=1, ls="--", alpha=0.5)
ax.set_xlabel("Training samples"); ax.set_ylabel("Best validation IoU")
ax.set_title("Dataset Size vs Model Performance\n(circles=SegFormer, squares=HRNet+OCR, dashed=trend)", fontweight="bold", pad=10)
ax.legend(handles=[mpatches.Patch(color=SF_C,label="SegFormer-B2"),
                   mpatches.Patch(color=HN_C,label="HRNet-W48+OCR")], framealpha=0)
ax.xaxis.grid(True, color=GRID_C, zorder=0)
ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig14_dataset_size_vs_iou.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig14 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 15 — Category difficulty ranking (avg IoU both models)
# ═══════════════════════════════════════════════════════════════════════════
cats_rank = sorted(CATS, key=lambda c: (sf[c]["iou"]+hn[c]["iou"])/2)
avg_iou   = [(sf[c]["iou"]+hn[c]["iou"])/2 for c in cats_rank]
sf_iou_r  = [sf[c]["iou"] for c in cats_rank]
hn_iou_r  = [hn[c]["iou"] for c in cats_rank]
y = np.arange(len(cats_rank))
fig, ax = plt.subplots(figsize=(9,6))
ax.barh(y, avg_iou, color="#888888", alpha=0.35, label="Mean IoU", zorder=2)
ax.scatter(sf_iou_r, y, color=SF_C, s=70, zorder=4, label="SegFormer-B2",  marker="o")
ax.scatter(hn_iou_r, y, color=HN_C, s=70, zorder=4, label="HRNet-W48+OCR", marker="s")
ax.set_yticks(y); ax.set_yticklabels(cats_rank)
ax.set_xlabel("IoU"); ax.set_xlim(0,1.05)
ax.set_title("Category Difficulty Ranking\n(sorted by mean IoU, hardest at bottom)", fontweight="bold", pad=10)
ax.xaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
ax.legend(framealpha=0)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig15_difficulty_ranking.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig15 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 16 — Parameter count comparison (from known architecture sizes)
# ═══════════════════════════════════════════════════════════════════════════
# Try to load models and count; fall back to documented values on failure
try:
    sys.path.insert(0, str(ROOT))
    from models.segformer.model import SegFormerSegmentation
    from models.hrnet_ocr.model import HRNetOCR
    import torch
    sf_model = SegFormerSegmentation(num_classes=2)
    hn_model  = HRNetOCR(num_classes=2)
    sf_params = sum(p.numel() for p in sf_model.parameters()) / 1e6
    hn_params = sum(p.numel() for p in hn_model.parameters())  / 1e6
    print(f"  Counted: SegFormer={sf_params:.1f}M, HRNet+OCR={hn_params:.1f}M")
except Exception as e:
    print(f"  Model import failed ({e}), using documented values")
    sf_params = 27.4   # SegFormer-B2 documented
    hn_params = 70.5   # HRNet-W48+OCR documented

labels   = ["SegFormer-B2", "HRNet-W48+OCR"]
params   = [sf_params, hn_params]
colors16 = [SF_C, HN_C]
fig, ax = plt.subplots(figsize=(6,5))
bars = ax.bar(labels, params, color=colors16, width=0.45, zorder=3)
for bar, p in zip(bars, params):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f"{p:.1f}M", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_ylabel("Parameters (millions)"); ax.set_ylim(0, max(params)*1.25)
ax.set_title("Model Size — Total Parameters", fontweight="bold", pad=10)
ax.yaxis.grid(True, color=GRID_C, zorder=0); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(OUT_DIR/"fig16_parameter_count.png", dpi=150, bbox_inches="tight")
plt.close(fig); print("fig16 done")

print(f"\nAll figures saved to: {OUT_DIR}")
print(f"Total: 16 figures")
