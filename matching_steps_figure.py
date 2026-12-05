"""
Figures for the implementation section: how feature matching and template
matching place one piece, step by step. Both use the same piece and its true box
(high-contrast photo, SAM pieces), so the two methods can be compared. Nothing
here changes the matchers; it repeats their steps with their own settings and
helper functions and shows the intermediate results.

usage: python matching_steps_figure.py
(needs detected_pieces_sam/blackbg_scrambled/ and boxed_images/blackbg_original/,
which run_pipeline.py saves)
Saves metrics/feature_matching_steps.png and metrics/template_matching_steps.png.
"""
import glob
import os

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

import feature_matching as fm
import preprocessing
import template_matching as tm

ORIGINAL = "inputs/blackbg/blackbg_original.jpeg"
PIECES_DIR = "detected_pieces_sam/blackbg_scrambled"
BOXES_DIR = "boxed_images/blackbg_original"
ROWS, COLS = 4, 4
PIECE = "piece_4.png"  # both matchers place it correctly, in row 2, col 2
CELL = (2, 2)
OUT_DIR = "metrics"

BLUE = (224, 125, 37)     # BGR of #257de0
YELLOW = (0, 166, 242)    # BGR of #f2a600
GREY = (160, 160, 160)
TEXT = "#191919"


def Rgb(img):
    return cv.cvtColor(img, cv.COLOR_BGR2RGB)


def SideBySide(left, right, gap=20):
    """Put two BGR images next to each other on a white canvas; returns it and right's x offset."""
    h = max(left.shape[0], right.shape[0])
    canvas = np.full((h, left.shape[1] + gap + right.shape[1], 3), 255, np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1] + gap:] = right
    return canvas, left.shape[1] + gap


def Outline(img, mask, color, thickness=2):
    contours, _ = cv.findContours((mask > 0).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    out = img.copy()
    cv.drawContours(out, contours, -1, color, thickness)
    return out


def ImagePanel(ax, image, caption):
    ax.imshow(image)
    ax.set_title(caption, loc="left", fontsize=9, color=TEXT)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def Save(fig, title, file_name):
    fig.tight_layout()
    fig.suptitle(title, x=0.01, y=1.06, ha="left", fontsize=13, color=TEXT)
    path = os.path.join(OUT_DIR, file_name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def FeatureFigure(piece, box, boxes, cell_size, piece_paths):
    """The steps of feature_matching.MatchPiece for one piece in its true box."""
    sift = cv.SIFT_create()
    matcher = cv.BFMatcher(cv.NORM_L2)
    mask = fm.BackgroundMask(piece)
    kp, desc = sift.detectAndCompute(cv.cvtColor(piece, cv.COLOR_BGR2GRAY), mask)
    box_kp, box_desc = sift.detectAndCompute(cv.cvtColor(box, cv.COLOR_BGR2GRAY), None)

    pairs = matcher.knnMatch(desc, box_desc, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < fm.RATIO_TEST * p[1].distance]
    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([box_kp[m.trainIdx].pt for m in good])
    M, inliers = cv.estimateAffinePartial2D(src, dst, method=cv.RANSAC,
                                            ransacReprojThreshold=fm.RANSAC_THRESHOLD)
    inliers = inliers.ravel().astype(bool)
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    angle = int(round(np.degrees(np.arctan2(-M[1, 0], M[0, 0])))) % 360

    # (a) keypoints on both
    canvas, off = SideBySide(piece, box)
    for k in kp:
        cv.circle(canvas, tuple(int(v) for v in k.pt), 3, YELLOW, 1)
    for k in box_kp:
        cv.circle(canvas, (int(k.pt[0]) + off, int(k.pt[1])), 3, YELLOW, 1)
    keypoints = canvas

    # (b) pairs that pass the ratio test, (c) RANSAC inliers vs rejected
    pairs_img, _ = SideBySide(piece, box)
    ransac_img, _ = SideBySide(piece, box)
    for (p, q), keep in zip(zip(src, dst), inliers):
        a, b = (int(p[0]), int(p[1])), (int(q[0]) + off, int(q[1]))
        cv.line(pairs_img, a, b, YELLOW, 1, cv.LINE_AA)
        cv.line(ransac_img, a, b, BLUE if keep else GREY, 2 if keep else 1, cv.LINE_AA)

    # (d) the piece moved by the fitted pose onto the box
    h, w = box.shape[:2]
    warped = cv.warpAffine(piece, M, (w, h))
    footprint = cv.warpAffine(mask, M, (w, h), flags=cv.INTER_NEAREST)
    placed = box.copy()
    placed[footprint > 0] = (0.5 * placed[footprint > 0] + 0.5 * warped[footprint > 0]).astype(np.uint8)
    placed = Outline(placed, footprint, BLUE)

    # (e) a fit the size check throws away: the smallest placed size over all pieces and boxes
    rejected = None
    for path in piece_paths:
        other = cv.imread(path, cv.IMREAD_COLOR)
        other_mask = fm.BackgroundMask(other)
        okp, odesc = sift.detectAndCompute(cv.cvtColor(other, cv.COLOR_BGR2GRAY), other_mask)
        for b in boxes:
            bkp, bdesc = sift.detectAndCompute(cv.cvtColor(b, cv.COLOR_BGR2GRAY), None)
            RM, n = fm.MatchPiece(matcher, okp, odesc, bkp, bdesc)
            if RM is None:
                continue
            ratio = max(other.shape[:2]) * float(np.hypot(RM[0, 0], RM[1, 0])) / cell_size
            if ratio < fm.MIN_SIZE_TO_CELL and (rejected is None or ratio < rejected[0]):
                rejected = (ratio, n, other, other_mask, b, RM)
    panels = [
        ("(a) SIFT keypoints on the piece\n({}) and its box ({})".format(len(kp), len(box_kp)), Rgb(keypoints)),
        ("(b) Pairs passing the ratio test\n(best match clearly beats 2nd): {}".format(len(good)), Rgb(pairs_img)),
        ("(c) RANSAC fits one rotation + scale\n+ shift: {} agree (blue), {} rejected".format(
            int(inliers.sum()), int((~inliers).sum())), Rgb(ransac_img)),
        ("(d) Piece moved by the fitted pose:\nrotated {} deg, scaled x{:.2f}".format(angle, scale), Rgb(placed)),
    ]
    if rejected is not None:
        ratio, n, other, other_mask, b, RM = rejected
        # The whole piece lands on a few pixels, so circle where it went
        oh, ow = other.shape[:2]
        cx, cy = RM @ np.array([ow / 2, oh / 2, 1.0])
        shown = b.copy()
        cv.circle(shown, (int(cx), int(cy)), 14, (71, 70, 236), 3)
        cv.circle(shown, (int(cx), int(cy)), 3, (71, 70, 236), -1)
        size = "under 0.1%" if ratio < 0.001 else "{:.1%}".format(ratio)
        panels.append(("(e) Rejected by the size check: {} pairs\nagree, but the whole piece shrinks to\n"
                       "{} of a cell (allowed {:.0%}-{:.0%})".format(
                           n, size, fm.MIN_SIZE_TO_CELL, fm.MAX_SIZE_TO_CELL), Rgb(shown)))
    # Near-square layout for the paper: (a)(b) / (c)(d) / (e) centred on the last row
    fig = plt.figure(figsize=(10, 10))
    grid = fig.add_gridspec(3, 4)
    slots = [grid[0, 0:2], grid[0, 2:4], grid[1, 0:2], grid[1, 2:4], grid[2, 1:3]]
    for slot, (caption, image) in zip(slots, panels):
        ImagePanel(fig.add_subplot(slot), image, caption)
    Save(fig, "Feature matching, step by step", "feature_matching_steps.png")


def TemplateFigure(piece, box):
    """The steps of template_matching.MatchingMethod and Refine for one piece in its true box."""
    mask = tm.BackgroundMask(piece)
    small_box = cv.resize(box, None, fx=tm.COARSE_RESOLUTION, fy=tm.COARSE_RESOLUTION, interpolation=cv.INTER_AREA)
    steps = max(int(round((tm.MAX_SCALE - tm.MIN_SCALE) / tm.COARSE_SCALE_STEP)), 2)
    scales = np.linspace(tm.MIN_SCALE, tm.MAX_SCALE, steps + 1)
    angles = np.arange(0, 360, tm.COARSE_ANGLE_STEP)
    coarse = np.full((len(scales), len(angles)), np.nan)
    candidates = []
    for i, s in enumerate(scales):
        for j, a in enumerate(angles):
            match = tm.MatchAtPose(small_box, piece, mask, s * tm.COARSE_RESOLUTION, int(a))
            if match is not None:
                coarse[i, j] = match[0]
                candidates.append((match[0], int(a), float(s)))
    candidates.sort(reverse=True)
    top = candidates[:tm.REFINE_CANDIDATES]

    # Refine each candidate the way template_matching.Refine does, recording the path
    best = None
    for _score, angle, scale in top:
        path = [(angle, scale)]
        current = tm.MatchAtPose(box, piece, mask, scale, angle)
        current = current if current is not None else (-1.0, (0, 0), None, None)
        improved = True
        while improved:
            improved = False
            for da, ds in ((tm.FINE_ANGLE_STEP, 0), (-tm.FINE_ANGLE_STEP, 0), (0, tm.SCALE_STEP), (0, -tm.SCALE_STEP)):
                na, ns = (angle + da) % 360, round(scale + ds, 2)
                if not tm.MIN_SCALE - 1e-9 <= ns <= tm.MAX_SCALE + 1e-9:
                    continue
                match = tm.MatchAtPose(box, piece, mask, ns, na)
                if match is not None and match[0] > current[0]:
                    current, angle, scale = match, na, ns
                    path.append((angle, scale))
                    improved = True
                    break
        if best is None or current[0] > best[0][0]:
            best = (current, angle, scale, path)
    (score, loc, rotated, rot_mask), angle, scale, path = best

    # The match map at the final pose: score for every position of the piece in the box
    response = cv.matchTemplate(box, rotated, cv.TM_CCOEFF_NORMED, None, rot_mask)
    response[~np.isfinite(response)] = -1

    placed = box.copy()
    h, w = rot_mask.shape
    region = placed[loc[1]:loc[1] + h, loc[0]:loc[0] + w]
    region[rot_mask > 0] = rotated[rot_mask > 0]
    footprint = np.zeros(box.shape[:2], np.uint8)
    footprint[loc[1]:loc[1] + h, loc[0]:loc[0] + w] = rot_mask
    placed = Outline(placed, footprint, BLUE)

    # Near-square layout for the paper: (a)(b) / (c) across the middle / (d)(e)
    fig = plt.figure(figsize=(10, 10.5))
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1.15, 1])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :]),
            fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])]
    piece_view, _ = SideBySide(piece, cv.cvtColor(mask, cv.COLOR_GRAY2BGR))
    ImagePanel(axes[0], Rgb(piece_view), "(a) Piece and its mask: only the\npiece's own pixels are compared")
    ImagePanel(axes[1], Rgb(box), "(b) Its box: one grid cell of the\noriginal plus a 30% margin")

    ax = axes[2]
    shown = np.ma.masked_invalid(coarse)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#efefef")
    image = ax.imshow(shown, cmap=cmap, aspect="auto", origin="lower", vmin=0, vmax=np.nanmax(coarse),
                      extent=(-tm.COARSE_ANGLE_STEP / 2, 360 - tm.COARSE_ANGLE_STEP / 2,
                              scales[0] - tm.COARSE_SCALE_STEP / 2, scales[-1] + tm.COARSE_SCALE_STEP / 2))
    for k, (_s, a, sc) in enumerate(top):
        ax.scatter(a, sc, s=70, facecolor="none", edgecolor="#f2a600", linewidth=2, zorder=3)
    ax.scatter(angle, scale, s=90, marker="*", color="#ec4647", zorder=4)
    ax.set_xlabel("Rotation (degrees)")
    ax.set_ylabel("Scale")
    # Above this nothing fits in the box, so the rest of the range is left off
    fits = np.where(~np.isnan(coarse).all(axis=1))[0]
    ax.set_ylim(scales[0] - tm.COARSE_SCALE_STEP / 2, scales[fits[-1]] + 1.5 * tm.COARSE_SCALE_STEP)
    ax.set_xticks([0, 90, 180, 270, 355])
    ax.set_title("(c) Coarse search at half size: every {} deg x {} scale up to {}\n(grey = too big for the box), "
                 "top {} circled, refined best = star".format(tm.COARSE_ANGLE_STEP, tm.COARSE_SCALE_STEP, tm.MAX_SCALE,
                                                             tm.REFINE_CANDIDATES), loc="left", fontsize=9, color=TEXT)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("Match score")
    bar.outline.set_visible(False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[3]
    ax.imshow(response, cmap="Blues", vmin=0, vmax=max(response.max(), 1e-6))
    ax.scatter(loc[0], loc[1], s=90, marker="*", color="#ec4647")
    ax.set_title("(d) After refining ({} steps of 1 deg\n/ 0.02): score at every position,\nbest = star".format(
        len(path) - 1), loc="left", fontsize=9, color=TEXT)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ImagePanel(axes[4], Rgb(placed), "(e) Pasted at the best pose:\nrotated {} deg, scaled x{:.2f},\nscore {:.2f}".format(
        angle, scale, score))
    Save(fig, "Template matching, step by step", "template_matching_steps.png")


def main():
    original = cv.imread(ORIGINAL, cv.IMREAD_COLOR)
    height, width = original.shape[:2]
    cell_size = max(width // COLS, height // ROWS)
    boxes = preprocessing.load_boxes(BOXES_DIR, COLS, ROWS)
    piece_paths = sorted(glob.glob(os.path.join(PIECES_DIR, "piece_*.png")))
    piece = cv.imread(os.path.join(PIECES_DIR, PIECE), cv.IMREAD_COLOR)
    box = boxes[CELL[0] * COLS + CELL[1]]
    os.makedirs(OUT_DIR, exist_ok=True)
    FeatureFigure(piece, box, boxes, cell_size, piece_paths)
    TemplateFigure(piece, box)


if __name__ == "__main__":
    main()
