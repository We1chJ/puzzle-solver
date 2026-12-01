import os
import sys
import time
import urllib.request

import cv2
import numpy as np
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

# Finds the pieces with Meta's Segment Anything model (SAM) instead of colour
# thresholds, so nothing needs tuning per photo. SAM outlines every object it
# sees (pieces, but also the drawings on them and patches of background), so
# the masks are then filtered down to the pieces using only relative rules.
#
# usage: python edge_detection_sam.py <image_path>
# saves detected_pieces_sam/<image name>/piece_N.png: a crop of the original
# photo with everything outside the piece set to black, which the matchers
# treat as background

MODEL_TYPE = "vit_b"   # smallest SAM; "vit_l" / "vit_h" are larger, slower and a bit more accurate
CHECKPOINT = os.path.join("models", "sam_vit_b_01ec64.pth")
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
DEVICE = "cpu"

# SAM works at 1024 px internally anyway, so the photo is shrunk to this before
# segmenting; the masks are scaled back up to crop from the full-size photo
SAM_MAX_SIDE = 1024

# SAM throws away masks it isn't confident in. Its defaults (0.88 / 0.95) also
# throw away whole pieces that are busy with colour or drawing, leaving only
# fragments of them, so they are lowered; the extra masks this lets through are
# removed by the filters below
PRED_IOU_THRESH = 0.7
STABILITY_SCORE_THRESH = 0.85

# A mask counts as inside another (e.g. a drawing on a piece) if this much of
# it is covered by a larger mask that was already kept
NESTED_FRACTION = 0.8

# Pieces are all roughly the same size. Tiny specks (smaller than SPECK_RATIO of
# the largest mask) are dropped first, so they don't drag the median down; then
# pieces make up most of what's left, and anything smaller than MIN_SIZE_RATIO
# of the median is a shadow or fragment (pieces measured 0.70-1.10x the
# median, extras 0.31-0.41x)
SPECK_RATIO = 0.25
MIN_SIZE_RATIO = 0.5

OUTPUT_FOLDER = "detected_pieces_sam"


def load_generator():
    """Load SAM, downloading the model file the first time."""
    if not os.path.exists(CHECKPOINT):
        os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)
        print("downloading SAM model (~375 MB) to", CHECKPOINT, flush=True)
        urllib.request.urlretrieve(CHECKPOINT_URL, CHECKPOINT)
    sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT)
    sam.to(DEVICE)
    return SamAutomaticMaskGenerator(sam, pred_iou_thresh=PRED_IOU_THRESH,
                                     stability_score_thresh=STABILITY_SCORE_THRESH)


def fill_outline(mask):
    """Keep the largest blob of a mask and fill it in, so lines drawn on the piece don't leave holes."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros(mask.shape, np.uint8)
    if contours:
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    return filled.astype(bool)


def find_piece_masks(img, generator):
    """
    Run SAM on img and keep only the masks that are whole pieces.

    Returns a list of boolean masks the size of img, one per piece.
    """
    h, w = img.shape[:2]
    shrink = min(1.0, SAM_MAX_SIDE / max(h, w))
    small = cv2.resize(img, (int(w * shrink), int(h * shrink)), interpolation=cv2.INTER_AREA)

    print("running SAM on {} x {}...".format(small.shape[1], small.shape[0]), flush=True)
    start = time.time()
    results = generator.generate(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    print("  SAM found {} masks in {:.1f}s".format(len(results), time.time() - start), flush=True)

    # Largest first, so a piece is kept before the drawings inside it
    results.sort(key=lambda r: r["area"], reverse=True)
    kept, touching, nested = [], 0, 0
    for r in results:
        m = r["segmentation"]
        # Pieces are fully in view, so anything touching the photo's edge is background
        if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
            touching += 1
            continue
        m = fill_outline(m)
        area = m.sum()
        if area == 0 or any(np.logical_and(m, k).sum() > NESTED_FRACTION * area for k in kept):
            nested += 1
            continue
        kept.append(m)

    largest = max((k.sum() for k in kept), default=0)
    candidates = [k for k in kept if k.sum() >= SPECK_RATIO * largest]
    median = np.median([k.sum() for k in candidates]) if candidates else 0
    pieces = [k for k in candidates if k.sum() >= MIN_SIZE_RATIO * median]
    print("  dropped {} touching the edge, {} inside another mask, {} too small".format(
        touching, nested, len(kept) - len(pieces)), flush=True)

    # Back to full size, ordered top to bottom so the numbering is stable
    full = [cv2.resize(p.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127 for p in pieces]
    full.sort(key=lambda m: (cv2.boundingRect(m.astype(np.uint8))[1], cv2.boundingRect(m.astype(np.uint8))[0]))
    return full


def detect_pieces(image_path, show=True):
    """Find the pieces in a photo and save them; returns the folder they were saved to."""
    img = cv2.imread(image_path)
    if img is None:
        sys.exit(f"could not read image: {image_path}")

    generator = load_generator()
    pieces = find_piece_masks(img, generator)
    print("pieces found:", len(pieces))

    # make image sub folder so output images dont overwrite each other
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join(OUTPUT_FOLDER, image_name)
    os.makedirs(out_dir, exist_ok=True)

    outlined = img.copy()
    for i, mask in enumerate(pieces):
        mask = mask.astype(np.uint8) * 255
        x, y, w, h = cv2.boundingRect(mask)
        # crop from the original photo and black out everything that isn't the piece
        crop = img[y:y + h, x:x + w].copy()
        crop[mask[y:y + h, x:x + w] == 0] = 0
        cv2.imwrite(os.path.join(out_dir, f"piece_{i + 1}.png"), crop)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(outlined, contours, -1, (0, 0, 255), max(2, img.shape[1] // 500))
        cv2.putText(outlined, str(i + 1), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    img.shape[1] / 1000, (0, 255, 255), max(2, img.shape[1] // 500))
    print("saved to:", out_dir)

    if show:
        # shrink the preview so a phone photo fits on screen
        scale = min(1.0, 1000 / max(img.shape[:2]))
        cv2.imshow("SAM pieces", cv2.resize(outlined, None, fx=scale, fy=scale))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return out_dir


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python edge_detection_sam.py <image_path>")
    detect_pieces(sys.argv[1])


if __name__ == "__main__":
    main()
