"""
Make the comparison graphs for the results section from the numbers recorded
in the batch runs (one run per combination, on one laptop).

usage: python metrics_graphs.py
Saves the graphs as PNGs in metrics/.
"""
import os

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT_DIR = "metrics"
TOTAL_PIECES = 16

# Input photos, described by what differs between them
CONDITIONS = ["High contrast", "Low contrast", "Colored"]  # blackbg, whitebg, coloredimg
DETECTORS = ["SAM", "Deterministic"]
MATCHERS = ["Feature", "Template"]

# Photos of the scattered pieces, for the background separation graph
SCRAMBLED_PHOTOS = {"High contrast": "inputs/blackbg/blackbg_scrambled.jpg",
                    "Low contrast": "inputs/whitebg/whitebg_scrambled.png",
                    "Colored": "inputs/coloredimg/coloredimg_scrambled.png"}
# Same as edge_detection.py: the background colour is the average of the
# top-left corner patch, and pixels farther than T from it count as piece
BACKGROUND_PATCH = 100
DETERMINISTIC_CUTOFF = 190

# Pieces each detector found in each photo: (real pieces found, extra false detections)
DETECTION = {
    ("SAM", "High contrast"): (16, 0),
    ("SAM", "Low contrast"): (16, 0),
    ("SAM", "Colored"): (16, 3),
    ("Deterministic", "High contrast"): (16, 0),
    ("Deterministic", "Low contrast"): (0, 0),
    ("Deterministic", "Colored"): (13, 0),
}

# (detector, matcher, condition): (correct pieces out of 16, total runtime in seconds, is_estimate)
# Correct = the right piece in the right cell, turned the right way (within ~20 degrees).
# Size is not checked: template matching often places the right piece too small.
# Counted cell by cell against the original; is_estimate=True would mark an unchecked guess.
RESULTS = {
    ("SAM", "Feature", "High contrast"): (8, 53, False),
    ("Deterministic", "Feature", "High contrast"): (7, 1, False),
    ("SAM", "Template", "High contrast"): (2, 1610, False),
    ("Deterministic", "Template", "High contrast"): (2, 701, False),
    ("SAM", "Feature", "Low contrast"): (7, 54, False),
    ("Deterministic", "Feature", "Low contrast"): (0, 1, False),  # no pieces detected
    ("SAM", "Template", "Low contrast"): (9, 664, False),
    ("Deterministic", "Template", "Low contrast"): (0, 1, False),  # no pieces detected
    ("SAM", "Feature", "Colored"): (16, 56, False),
    ("Deterministic", "Feature", "Colored"): (13, 3, False),
    ("SAM", "Template", "Colored"): (12, 12245, False),  # 14 in the right cell, 2 of them turned wrong
    ("Deterministic", "Template", "Colored"): (3, 10093, False),
}

# Colour = detector, fill = matcher (solid = feature, hatched = template)
DETECTOR_COLOR = {"SAM": "#257de0", "Deterministic": "#f47230"}
MATCHER_HATCH = {"Feature": "", "Template": "///"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "hatch.linewidth": 1.0,
})


def FormatTime(seconds):
    """1 -> '1 s', 664 -> '11 min', 12245 -> '3.4 h'."""
    if seconds < 60:
        return "{} s".format(seconds)
    if seconds < 3600:
        return "{:.0f} min".format(seconds / 60)
    return "{:.1f} h".format(seconds / 3600)


def Save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def DetectionGraph():
    """Share of the real pieces found (solid) plus false detections (hatched), as % of the puzzle's pieces."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(CONDITIONS))
    width = 0.36
    for k, detector in enumerate(DETECTORS):
        pos = x + (k - 0.5) * width
        found = [100 * DETECTION[(detector, c)][0] / TOTAL_PIECES for c in CONDITIONS]
        extra = [100 * DETECTION[(detector, c)][1] / TOTAL_PIECES for c in CONDITIONS]
        color = DETECTOR_COLOR[detector]
        ax.bar(pos, found, width * 0.92, color=color, label=detector)
        ax.bar(pos, extra, width * 0.92, bottom=found, color="white", edgecolor=color,
               hatch="///", linewidth=1.0)
        for p, f, e in zip(pos, found, extra):
            label = "{:.0f}%".format(f) + (" +{:.0f}%".format(e) if e else "")
            ax.text(p, f + e + 2, label, ha="center", va="bottom", color=TEXT, fontsize=9)
    ax.axhline(100, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.text(1.01, 100, "All pieces", transform=ax.get_yaxis_transform(), ha="left", va="center",
            color=TEXT_SECONDARY, fontsize=8)
    ax.set_xticks(x, CONDITIONS)
    ax.set_ylabel("Pieces detected")
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100, 125], ["0%", "25%", "50%", "75%", "100%", "125%"])
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    handles = [Patch(color=DETECTOR_COLOR[d], label=d) for d in DETECTORS]
    handles.append(Patch(facecolor="white", edgecolor=TEXT_SECONDARY, hatch="///", label="False detections"))
    ax.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_title("Piece detection: SAM vs. deterministic", loc="left", color=TEXT, pad=28)
    Save(fig, "detection.png")


def AccuracyHeatmaps():
    """One image per photo: a 2x2 grid (detector x matcher) of correct pieces out of 16."""
    file_names = {"High contrast": "accuracy_high_contrast.png",
                  "Low contrast": "accuracy_low_contrast.png",
                  "Colored": "accuracy_colored.png"}
    titles = {"High contrast": "Placement accuracy: high contrast, no color",
              "Low contrast": "Placement accuracy: low contrast, no color",
              "Colored": "Placement accuracy: colored"}
    for condition in CONDITIONS:
        fig, ax = plt.subplots(figsize=(4, 3.4))
        grid = np.array([[RESULTS[(d, m, condition)][0] for m in MATCHERS] for d in DETECTORS])
        image = ax.imshow(grid, cmap="Blues", vmin=0, vmax=TOTAL_PIECES)
        for i, d in enumerate(DETECTORS):
            for j, m in enumerate(MATCHERS):
                correct = RESULTS[(d, m, condition)][0]
                color = "white" if correct > TOTAL_PIECES * 0.55 else TEXT
                ax.text(j, i, "{}/{}".format(correct, TOTAL_PIECES), ha="center", va="center",
                        color=color, fontsize=11)
        ax.set_xticks(range(len(MATCHERS)), MATCHERS)
        ax.set_yticks(range(len(DETECTORS)), DETECTORS)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(True)  # outline, so 0/16 cells don't fade into the page
            spine.set_color(GRID)
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label("Correct pieces")
        bar.outline.set_visible(False)
        ax.set_title(titles[condition], loc="left", color=TEXT, fontsize=10)
        Save(fig, file_names[condition])


def RuntimeGraph():
    """Total runtime per combination on a log scale."""
    combos = [(d, m) for m in MATCHERS for d in DETECTORS]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(CONDITIONS))
    width = 0.2
    for k, (d, m) in enumerate(combos):
        pos = x + (k - 1.5) * width
        seconds = [RESULTS[(d, m, c)][1] for c in CONDITIONS]
        ax.bar(pos, seconds, width * 0.9, color=DETECTOR_COLOR[d] if not MATCHER_HATCH[m] else "white",
               edgecolor=DETECTOR_COLOR[d], hatch=MATCHER_HATCH[m], linewidth=1.0)
        for p, s, c in zip(pos, seconds, CONDITIONS):
            failed = RESULTS[(d, m, c)][0] == 0 and DETECTION[(d, c)][0] == 0
            ax.text(p, s * 1.15, "no pieces" if failed else FormatTime(s), ha="center", va="bottom",
                    color=TEXT, fontsize=7, rotation=90)
    ax.set_yscale("log")
    ticks = [1, 10, 60, 600, 3600, 36000]
    ax.set_yticks(ticks, ["1 s", "10 s", "1 min", "10 min", "1 h", "10 h"])
    ax.set_ylim(0.7, 2e5)
    ax.set_xticks(x, CONDITIONS)
    ax.set_ylabel("Total runtime (log scale)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    handles = [Patch(color=DETECTOR_COLOR[d], label=d) for d in DETECTORS]
    handles += [Patch(facecolor="white", edgecolor=TEXT_SECONDARY, hatch=MATCHER_HATCH[m] or None,
                      label=m + " matching") for m in MATCHERS]
    ax.legend(handles=handles, frameon=False, loc="upper left", ncol=4)
    ax.set_title("Total runtime per detector + matcher combination", loc="left", color=TEXT)
    Save(fig, "runtime.png")


def BackgroundSeparation():
    """
    Per photo, how far each pixel's colour is from the background colour, with
    the deterministic detector's cutoff marked: only pixels past it can become pieces.
    """
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(10, 3.4), sharex=True, sharey=True)
    bins = np.arange(0, 445, 5)
    for ax, condition in zip(axes, CONDITIONS):
        img = cv.imread(SCRAMBLED_PHOTOS[condition], cv.IMREAD_COLOR).astype(np.float32)
        background = img[:BACKGROUND_PATCH, :BACKGROUND_PATCH].mean(axis=(0, 1))
        dist = np.linalg.norm(img - background, axis=2).ravel()
        share, edges = np.histogram(dist, bins=bins)
        share = 100 * share / dist.size
        left, widths = edges[:-1], np.diff(edges)
        below = left < DETERMINISTIC_CUTOFF
        ax.bar(left[below], share[below], widths[below] * 0.9, align="edge", color="#b3b3b3")
        ax.bar(left[~below], share[~below], widths[~below] * 0.9, align="edge", color="#257de0")
        ax.axvline(DETERMINISTIC_CUTOFF, color=TEXT, linestyle="--", linewidth=1)
        above = 100 * (dist > DETERMINISTIC_CUTOFF).mean()
        ax.text(0.97, 0.95, "{:.1f}% of pixels\npast the cutoff".format(above) if above >= 0.1
                else "<0.1% of pixels\npast the cutoff", transform=ax.transAxes, ha="right", va="top",
                color=TEXT, fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 100)
        ax.set_yticks([0.001, 0.01, 0.1, 1, 10, 100], ["0.001%", "0.01%", "0.1%", "1%", "10%", "100%"])
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.set_title(condition, color=TEXT, fontsize=10)
        ax.set_xlabel("Colour distance from background")
    axes[0].set_ylabel("Share of pixels (log scale)")
    handles = [Patch(color="#b3b3b3", label="Treated as background"),
               Patch(color="#257de0", label="Can become a piece"),
               plt.Line2D([], [], color=TEXT, linestyle="--", label="Deterministic cutoff ({})".format(
                   DETERMINISTIC_CUTOFF))]
    fig.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(0.06, 0.93), ncol=3)
    fig.suptitle("How well each background separates from the pieces", x=0.06, ha="left", y=1.08, color=TEXT)
    Save(fig, "background_separation.png")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    BackgroundSeparation()
    DetectionGraph()
    AccuracyHeatmaps()
    RuntimeGraph()
