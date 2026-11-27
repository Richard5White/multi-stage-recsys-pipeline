#!/usr/bin/env python
"""Generate the reviewed static figures used by the public README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "results/public/metrics_summary.json").read_text(encoding="utf-8"))
OUT = ROOT / "assets/figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2563EB"
BLUE_LIGHT = "#93C5FD"
ORANGE = "#EA580C"
GOLD = "#D97706"
INK = "#172033"
GRID = "#E5E7EB"


def style(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=18)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color="#667085")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5E1")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def recall_chart():
    rows = DATA["recall_final"]
    labels = ["Popularity", "ItemCF", "Two-Tower", "RRF fusion"]
    keys = ["hot", "itemcf", "two_tower", "fusion"]
    metrics = ["recall@10", "recall@20", "recall@50"]
    colors = [BLUE_LIGHT, BLUE, ORANGE]
    y = np.arange(len(labels))
    height = 0.22
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=180)
    for idx, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [rows[k][metric] for k in keys]
        bars = ax.barh(y + (idx - 1) * height, vals, height, color=color, label=metric.title())
        for bar, value in zip(bars, vals):
            ax.text(value + 0.005, bar.get_y() + bar.get_height()/2, f"{value:.3f}",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.37)
    ax.set_xlabel("Recall")
    style(ax, "Recall-channel comparison", "MovieLens-1M final split · 3,504 users")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "recall_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ranking_chart():
    rows = DATA["ranking_final"]
    labels = ["DeepFM", "DIN", "ESMM", "DIN + calibrated prior"]
    keys = ["deepfm", "din", "esmm", "din_calibrated_blend"]
    r = [rows[k]["recall@10"] for k in keys]
    n = [rows[k]["ndcg@10"] for k in keys]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=180)
    width = 0.34
    bars1 = ax.bar(x - width/2, r, width, color=BLUE, label="Recall@10")
    bars2 = ax.bar(x + width/2, n, width, color=GOLD, label="NDCG@10")
    for bars in (bars1, bars2):
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, value+0.002, f"{value:.3f}",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.14)
    ax.set_ylabel("Metric value")
    style(ax, "Ranking and calibrated fusion", "Final split · calibrated alpha selected on validation")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "ranking_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ann_chart():
    rows = DATA["inference_benchmark"]["faiss_batch512"]
    labels = ["Flat", "IVF100 / probe10", "HNSW32 / ef64"]
    keys = ["flat", "ivf100_probe10", "hnsw32_ef64"]
    qps = np.asarray([rows[k]["qps"] for k in keys]) / 1000.0
    recall = np.asarray([rows[k]["recall_vs_flat@50"] for k in keys]) * 100.0
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=180)
    colors = ["#94A3B8", ORANGE, BLUE]
    ax.scatter(qps, recall, s=150, c=colors, edgecolor=INK, linewidth=0.8, zorder=3)
    offsets = [(6, -16), (6, -18), (6, 8)]
    for x, y, label, offset in zip(qps, recall, labels, offsets):
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlim(40, 360)
    ax.set_ylim(94.5, 100.5)
    ax.set_xlabel("Throughput (thousand queries/s)")
    ax.set_ylabel("Recall vs Flat@50 (%)")
    style(ax, "FAISS speed-quality trade-off", "Batch 512 · in-process CPU indexes · 40 timed repeats")
    ax.grid(axis="both", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "faiss_tradeoff.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    recall_chart()
    ranking_chart()
    ann_chart()
    print(f"WROTE_FIGURES={OUT}")
