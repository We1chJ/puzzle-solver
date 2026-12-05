"""
Figure for the implementation section: how each piece detector works, step by step,
on the high-contrast photo. Row 1 is the deterministic (colour threshold) detector,
row 2 is SAM. Nothing here changes the detectors; it repeats their steps and shows
the intermediate results.

usage: python detection_steps_figure.py
Saves metrics/detection_steps_deterministic.png and metrics/detection_steps_sam.png.
Runs SAM once (about a minute on CPU).
"""
import os

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import edge_detection_sam as sam_detector

PHOTO = "inputs/blackbg/blackbg_scrambled.jpg"
OUT_DIR = "metrics"

# The deterministic detector's settings, as written inside edge_detection.detect_pieces
BACKGROUND_PATCH = 100
CUTOFF = 190
KERNEL = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
AREA_THRESHOLD = 40000

SAM_COLOR = "#257de0"
TEXT = "#191919"


def Rgb(img):
    return cv.cvtColor(img, cv.COLOR_BGR2RGB)


def Outlines(img, masks, color, thickness):
    """Draw each mask's outline on a copy of img (BGR, color given as hex)."""
    bgr = tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))
    out = img.copy()
    for m in masks:
        contours, _ = cv.findContours(m.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        cv.drawContours(out, contours, -1, bgr, thickness)
    return out


def DeterministicSteps(img):
    """The same steps as edge_detection.detect_pieces, keeping each intermediate result."""
    background = np.mean(img[:BACKGROUND_PATCH, :BACKGROUND_PATCH], axis=(0, 1))
    dist = np.linalg.norm(img.astype(np.float32) - background, axis=2)
    cutoff_mask = (dist > CUTOFF).astype(np.uint8) * 255
    clean = cv.morphologyEx(cv.morphologyEx(cutoff_mask, cv.MORPH_CLOSE, KERNEL), cv.MORPH_OPEN, KERNEL)
    contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    pieces = [c for c in contours if cv.contourArea(c) > AREA_THRESHOLD]
    return dist, cutoff_mask, pieces


def SamSteps(img):
    """The same steps as edge_detection_sam.find_piece_masks, keeping each intermediate result."""
    h, w = img.shape[:2]
    shrink = min(1.0, sam_detector.SAM_MAX_SIDE / max(h, w))
    small = cv.resize(img, (int(w * shrink), int(h * shrink)), interpolation=cv.INTER_AREA)
    generator = sam_detector.load_generator()
    results = generator.generate(Rgb(small))
    all_masks = [r["segmentation"] for r in results]

    results.sort(key=lambda r: r["area"], reverse=True)
    kept = []
    for r in results:
        m = r["segmentation"]
        if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
            continue
        m = sam_detector.fill_outline(m)
        area = m.sum()
        if area == 0 or any(np.logical_and(m, k).sum() > sam_detector.NESTED_FRACTION * area for k in kept):
            continue
        kept.append(m)
    largest = max((k.sum() for k in kept), default=0)
    pieces = [k for k in kept if k.sum() >= sam_detector.SPECK_RATIO * largest]
    refined = sam_detector.refine_pieces(small, pieces, generator)
    return small, all_masks, pieces, refined


def RefinementZoom(small, pieces, refined):
    """Crop around the piece the second pass changed most: first mask, prompt box, refined mask."""
    growth = [r.sum() / max(p.sum(), 1) for p, r in zip(pieces, refined)]
    i = int(np.argmax(growth))
    x, y, w, h = cv.boundingRect(pieces[i].astype(np.uint8))
    dx, dy = sam_detector.BOX_MARGIN * w, sam_detector.BOX_MARGIN * h
    box = (max(0, x - dx), max(0, y - dy), min(small.shape[1] - 1, x + w + dx), min(small.shape[0] - 1, y + h + dy))
    view = Outlines(small, [refined[i]], SAM_COLOR, 3)
    view = Outlines(view, [pieces[i]], "#f2a600", 2)
    pad = 0.15 * max(box[2] - box[0], box[3] - box[1])
    x1, y1 = int(max(0, box[0] - pad)), int(max(0, box[1] - pad))
    x2, y2 = int(min(small.shape[1], box[2] + pad)), int(min(small.shape[0], box[3] + pad))
    return view[y1:y2, x1:x2], (box[0] - x1, box[1] - y1, box[2] - box[0], box[3] - box[1]), growth[i]


def main():
    img = cv.imread(PHOTO, cv.IMREAD_COLOR)
    dist, cutoff_mask, det_pieces = DeterministicSteps(img)
    small, all_masks, sam_pieces, refined = SamSteps(img)
    zoom, box, growth = RefinementZoom(small, sam_pieces, refined)
    print("deterministic pieces:", len(det_pieces), "| SAM masks:", len(all_masks),
          "| SAM pieces:", len(sam_pieces), "| biggest second-pass change: {:.0%}".format(growth - 1))

    thick = max(2, img.shape[1] // 300)
    sample = img.copy()
    cv.rectangle(sample, (0, 0), (BACKGROUND_PATCH, BACKGROUND_PATCH), (48, 114, 244), thick * 4)
    det_outlined = img.copy()
    cv.drawContours(det_outlined, det_pieces, -1, (48, 114, 244), thick)

    deterministic = [
        ("(a) Input photo, background sampled\nfrom the top-left corner", Rgb(sample), None),
        ("(b) Colour distance from the\nbackground colour (darker = farther)", dist, "Oranges"),
        ("(c) Pixels past the cutoff ({})".format(CUTOFF), cutoff_mask, "gray"),
        ("(d) Gaps closed, specks removed,\nsmall blobs dropped: {} pieces".format(len(det_pieces)),
         Rgb(det_outlined), None)]
    sam = [
        ("(a) Input photo, shrunk to\n{} px for SAM".format(sam_detector.SAM_MAX_SIDE), Rgb(small), None),
        ("(b) Every mask SAM proposes\n({}, incl. drawings on pieces)".format(len(all_masks)),
         Rgb(Outlines(small, all_masks, "#f2a600", 2)), None),
        ("(c) Edge-touching, nested and\nsmall masks removed: {} pieces".format(len(sam_pieces)),
         Rgb(Outlines(small, sam_pieces, SAM_COLOR, 2)), None),
        ("(d) Second pass on one piece:\nfirst mask (yellow), box prompt\n(dashed), refined mask (blue)", Rgb(zoom), None)]

    os.makedirs(OUT_DIR, exist_ok=True)
    StepFigure(deterministic, "Deterministic piece detection, step by step", "detection_steps_deterministic.png")
    StepFigure(sam, "SAM piece detection, step by step", "detection_steps_sam.png", box=box)


def StepFigure(panels, title, file_name, box=None):
    """One row of step panels; box (x, y, w, h) is drawn dashed on the last panel if given."""
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 4.6))
    for ax, (caption, image, cmap) in zip(axes, panels):
        ax.imshow(image, cmap=cmap)
        ax.set_title(caption, loc="left", fontsize=9, color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    if box is not None:
        bx, by, bw, bh = box
        axes[-1].add_patch(Rectangle((bx, by), bw, bh, fill=False, edgecolor="white", linestyle="--", linewidth=1.5))
    fig.tight_layout()
    fig.suptitle(title, x=0.01, y=1.06, ha="left", fontsize=13, color=TEXT)
    path = os.path.join(OUT_DIR, file_name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
