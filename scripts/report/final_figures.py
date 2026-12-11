"""Figures for the final report, built only from versioned result files.

Inputs (all tracked in Git):
  data/results/temporal_model/loso_folds.csv   grouped cross-validation counts
  data/results/form/metrics.json               form classifier confusion matrices
  out.mp4                                      recorded live-demo session (optional)

Outputs: docs/report/figures/{counting_cv.pdf, form_confusion.pdf, demo_frames.jpg}

    python scripts/report/final_figures.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/report/figures"

# Validated categorical slots 1-3 (light mode) and chart chrome.
SERIES = ("#257de0", "#f47230", "#00b894")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def counting_figure(path: Path) -> None:
    rows = list(csv.DictReader((ROOT / "data/results/temporal_model/loso_folds.csv").open()))
    methods = [("hybrid", "Midpoint hybrid (2D angle)"),
               ("rule_3d", "3D knee-angle rule"),
               ("temporal", "Learned temporal counter")]
    groups = [("mmfit", "MM-Fit"), ("fit3d", "FIT3D")]
    exact, mae, labels = {}, {}, []
    for key, name in groups:
        sub = [r for r in rows if r["dataset"] == key]
        folds = len({r["group"] for r in sub})
        labels.append(f"{name}\n{len(sub)} clips, {folds} folds")
        for m, _ in methods:
            err = np.array([int(r[m]) - int(r["true_count"]) for r in sub])
            exact[key, m] = 100 * np.mean(err == 0)
            mae[key, m] = np.mean(np.abs(err))

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.45))
    x = np.arange(len(groups))
    w = 0.26
    panels = [(axes[0], exact, "Clips counted exactly (%)", "{:.0f}%", (0, 112)),
              (axes[1], mae, "Count MAE (reps per clip)", "{:.2f}", None)]
    for ax, values, ylabel, fmt, ylim in panels:
        for i, (m, name) in enumerate(methods):
            v = [values[g, m] for g, _ in groups]
            bars = ax.bar(x + (i - 1) * w, v, w, color=SERIES[i], label=name,
                          edgecolor="white", linewidth=1.5, zorder=2)
            for b, val in zip(bars, v):
                # + 1e-9 rounds half up (2.125 -> 2.13), matching docs/temporal_model.md
                ax.annotate(fmt.format(val + 1e-9), (b.get_x() + b.get_width() / 2, b.get_height()),
                            xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7, color=INK)
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.tick_params(length=0)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(0, max(values.values()) * 1.15)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=7.5)
    fig.text(0.5, -0.02, "Grouped cross-validation: every clip is scored once by a model that never "
             "saw its subject (FIT3D) or session (MM-Fit).", ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def confusion_figure(path: Path) -> None:
    res = json.loads((ROOT / "data/results/form/metrics.json").read_text())["results"]
    panels = [("all/fault/rule", "Fixed-threshold rule (no training)"),
              ("view/fault/forest", "Random forest, leave-one-view-out")]
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.55))
    for ax, (key, title) in zip(axes, panels):
        r = res[key]
        cm = np.asarray(r["confusion"], float)
        names = [c.replace("_", "\n") for c in r["classes"]]
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Recorded as")
        ax.set_title(f"{title}\nbalanced accuracy {r['balanced_accuracy']:.2f}",
                     fontsize=8, color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.5, -0.01, "Cells show rep counts (148 reps, 18 videos); shading is the row share.",
             ha="center", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def demo_figure(video: Path, frames: list[int], path: Path) -> None:
    import cv2

    cap = cv2.VideoCapture(str(video))
    tiles = []
    for i in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"Could not read frame {i} from {video}")
        tiles.append(img)
    top, bottom = np.hstack(tiles[:2]), np.hstack(tiles[2:4])
    gap = np.full((8, top.shape[1], 3), 255, np.uint8)
    cv2.imwrite(str(path), np.vstack([top, gap, bottom]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demo-video", type=Path, default=ROOT / "out.mp4")
    ap.add_argument("--demo-frames", type=int, nargs=4, default=[103, 583, 747, 1212],
                    help="Four frame indices: bottom of a rep, good rep, forward lean, shallow")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    counting_figure(OUT / "counting_cv.pdf")
    confusion_figure(OUT / "form_confusion.pdf")
    if args.demo_video.is_file():
        demo_figure(args.demo_video, args.demo_frames, OUT / "demo_frames.jpg")
    else:
        print(f"skipped demo frames: {args.demo_video} not found")
    print(f"wrote figures to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
