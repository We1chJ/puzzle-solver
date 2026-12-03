from __future__ import print_function
import glob
import os
import sys
import time

import cv2 as cv
import numpy as np

import preprocessing

## [global_variables]
image_window = "Source Image"
solved_window = "Solved Puzzle"
SOLVED_PATH = "solved.png"

# Each piece is searched for in every box of the original image sliced up by the cols x rows
# Its score for a box is the best match there, and each box then goes to one piece, highest scores first

# resizing range for the piece image to search for because template matching is sensitive to scale
MIN_SCALE = 0.3
MAX_SCALE = 1.2
SCALE_STEP = 0.02

# template matching requires angle and scale to be similar to be accurate, but trying all combination per piece per box is too slow
# optimization with two step process
# 1) coarse searching with small steps first 2) refine find the best one among the top candidates
COARSE_ANGLE_STEP = 5 
COARSE_SCALE_STEP = 0.05
FINE_ANGLE_STEP = 1
COARSE_RESOLUTION = 0.5 # shrink the piece and box down for faster pass
REFINE_CANDIDATES = 3

# since all pieces are taken in the same photo, they share the same scale (this is not the same scale on the original image)
# scores and samples used to find that standard scale in the photo for these pieces to be searched for
CONFIDENT_SCORE = 0.7 # confidence score for matching
SCALE_SAMPLES = 3 # number of pieces that need to match confidently to determine the shared scale
SHARED_SCALE_TOLERANCE = 0.05 #  all other pieces need to be within this tolerance

# dark background threshold as 0 to be ignored during matching
BACKGROUND_THRESHOLD = 0
## [global_variables]


def main(argv, show=True, solved_path=SOLVED_PATH):

    if len(argv) != 5:
        print('Wrong number of parameters')
        print('Usage:\ntemplate_matching.py <original_image> <boxes_dir> <pieces_dir> <rows> <cols>')
        return -1

    ## [load_image]
    img = cv.imread(argv[0], cv.IMREAD_COLOR)
    rows, cols = int(argv[3]), int(argv[4])
    boxes = preprocessing.load_boxes(argv[1], cols, rows)
    piece_paths = sorted(glob.glob(os.path.join(argv[2], "piece_*.png")))

    if img is None or boxes is None or not piece_paths:
        print('Can\'t read the original image, find all {} boxes in {} or find any pieces'.format(
            rows * cols, argv[1]))
        return -1
    
    ## [load_image]
    print('Loaded original {} ({} x {}), {} boxes from {}, {} pieces from {}, grid {} rows x {} cols'.format(
        argv[0], img.shape[1], img.shape[0], len(boxes), argv[1], len(piece_paths), argv[2], rows, cols),
        flush=True)

    # matching
    placements, solved = Solve(img, boxes, piece_paths, rows, cols)

    for path, (row, col, angle) in placements.items():
        print('{}: row {}, col {}, rotated {} deg'.format(os.path.basename(path), row, col, angle))

    cv.imwrite(solved_path, solved)
    print('Solved puzzle saved to', solved_path)
    if not show:
        return 0
    print('Showing results, press any key in an image window to exit', flush=True)

    # draw answer keys on top of the orignal image for display
    img_display = img.copy()
    cell_h, cell_w = img.shape[0] / rows, img.shape[1] / cols
    for path, (row, col, _angle) in placements.items():
        cv.rectangle(img_display, (int(col * cell_w), int(row * cell_h)),
                     (int((col + 1) * cell_w), int((row + 1) * cell_h)), (0, 255, 0), 2)
        cv.putText(img_display, os.path.splitext(os.path.basename(path))[0],
                   (int((col + 0.5) * cell_w) - 30, int((row + 0.5) * cell_h)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv.namedWindow(image_window, cv.WINDOW_AUTOSIZE)
    cv.namedWindow(solved_window, cv.WINDOW_AUTOSIZE)
    cv.imshow(image_window, img_display)
    cv.imshow(solved_window, solved)

    cv.waitKey(0)
    return 0


def Solve(img, boxes, piece_paths, rows, cols):
    """
    Score every piece against every box, give each box to one piece and
    assemble the solved puzzle.

    Returns:
        placements: {piece path: (row, col, rotation in degrees)}, for the
            pieces that got a box they fit in
        solved: the pieces pasted where they belong, the same size as img
    """
    height, width = img.shape[:2]
    bounds = preprocessing.box_bounds(width, height, cols, rows)
    solved = np.zeros_like(img)
    templs = [cv.imread(path, cv.IMREAD_COLOR) for path in piece_paths]

    # Search the full scale range until enough pieces match confidently to
    # tell the shared scale. results[i] = {(row, col): match in that box}
    results = [None] * len(templs)
    confident_scales = []
    print('Step 1: full scale search ({:.2f}-{:.2f}) until {} pieces score >= {}'.format(
        MIN_SCALE, MAX_SCALE, SCALE_SAMPLES, CONFIDENT_SCORE), flush=True)

    # find confidence matches to determine roughly the scale factor for the pieces in the photo, so the rest can be searched in a narrow range
    for i, templ in enumerate(templs):
        if len(confident_scales) >= SCALE_SAMPLES:
            break
        results[i] = SearchBoxes(boxes, templ, MIN_SCALE, MAX_SCALE, cols, i, piece_paths)
        best = max(results[i].values(), key=lambda m: m[0], default=None)
        if best is not None and best[0] >= CONFIDENT_SCORE:
            confident_scales.append(best[5])
            print('  confident ({}/{})'.format(len(confident_scales), SCALE_SAMPLES), flush=True)

    if confident_scales:
        # get the shared scale
        shared = float(np.median(confident_scales))
        low, high = shared * (1 - SHARED_SCALE_TOLERANCE), shared * (1 + SHARED_SCALE_TOLERANCE)
        print('Shared scale {:.2f} (from {} confident pieces), searching {:.2f}-{:.2f}'.format(
            shared, len(confident_scales), low, high))
        # Every piece not already matched confidently is searched near the shared scale
        print('Step 2: searching the remaining pieces near the shared scale', flush=True)
        for i, templ in enumerate(templs):
            best = max(results[i].values(), key=lambda m: m[0], default=None) if results[i] is not None else None
            if best is None or best[0] < CONFIDENT_SCORE:
                results[i] = SearchBoxes(boxes, templ, low, high, cols, i, piece_paths)
    else:
        print('Warning: no piece matched confidently, so each keeps its own scale')

    # Give each box to one piece, taking the highest scores first
    print('Step 3: placing pieces into the grid', flush=True)
    scores = []
    for matches in results:
        score = np.full((rows, cols), -1.0)
        for (r, c), match in matches.items():
            score[r, c] = match[0]
        scores.append(score)
    cells = AssignCells(scores, rows, cols)

    # Paste the pieces into the solved image, and return the placements
    placements = {}
    for i, cell in cells.items():
        name = os.path.basename(piece_paths[i])
        if cell not in results[i]:
            print('{}: got row {}, col {} but doesn\'t fit in that box, piece skipped'.format(name, cell[0], cell[1]))
            continue
        score, loc, placed, footprint, angle, scale = results[i][cell]
        print('{}: row {}, col {}, score {:.3f}, rotated {} deg, scale {:.2f}'.format(
            name, cell[0], cell[1], score, angle, scale))

        # Paste only the piece's own pixels, so neighbouring tabs and holes
        # interlock; loc is inside the box, so the box's corner is added
        _r, _c, x1, y1, _x2, _y2 = bounds[cell[0] * cols + cell[1]]
        x, y = x1 + loc[0], y1 + loc[1]
        h, w = footprint.shape
        region = solved[y:y + h, x:x + w]
        region[footprint > 0] = placed[footprint > 0]
        placements[piece_paths[i]] = cell + (angle,)
    return placements, solved


def SearchBoxes(boxes, templ, min_scale, max_scale, cols, i, piece_paths):
    """
    Run MatchingMethod for one piece in every box.

    Returns:
        {(row, col): (score, top-left location in the box, rotated piece,
        piece mask, angle, scale)} for the boxes the piece fits in
    """
    print('[{}/{}] {}: searching every box...'.format(
        i + 1, len(piece_paths), os.path.basename(piece_paths[i])), flush=True)
    start = time.time()
    matches = {}
    for b, box in enumerate(boxes):
        try:
            match = MatchingMethod(box, templ, min_scale, max_scale)
        except ValueError:
            continue  # the piece is larger than this box at every scale tried
        if match[2] is not None:
            matches[divmod(b, cols)] = match
    if matches:
        cell, best = max(matches.items(), key=lambda item: item[1][0])
        print('  done in {:.1f}s: best box row {}, col {}, score {:.3f}, angle {}, scale {:.2f}'.format(
            time.time() - start, cell[0], cell[1], best[0], best[4], best[5]), flush=True)
    else:
        print('  done in {:.1f}s: the piece fits in no box'.format(time.time() - start), flush=True)
    return matches


def BackgroundMask(templ):
    """
    Mask of the piece: 255 on the piece, 0 on the black background around it.

    Only dark pixels connected to the image border count as background, so
    dark printed lines inside the piece are kept, however dark they are.
    """
    gray = cv.cvtColor(templ, cv.COLOR_BGR2GRAY)
    dark = (gray <= BACKGROUND_THRESHOLD).astype(np.uint8)
    _n, labels = cv.connectedComponents(dark, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border != 0]  # label 0 is the non-dark pixels
    background = np.isin(labels, border)
    return np.where(background, 0, 255).astype(np.uint8)


def MatchingMethod(img, templ, min_scale, max_scale):
    """
    Find where a piece sits in the original image, and how it is rotated.

    Every rotation, and scales from min_scale to max_scale, are tried on
    half-size copies of the piece and the original. The best few candidates are then refined at full size by
    stepping the angle and scale while the score improves.

    Returns:
        (score, top-left location, rotated piece, piece mask, angle, scale)
    """
    templ_mask = BackgroundMask(templ)
    small_img = cv.resize(img, None, fx=COARSE_RESOLUTION, fy=COARSE_RESOLUTION,
                          interpolation=cv.INTER_AREA)
    coarse = []
    # A narrow range still gets its ends and middle tried
    steps = max(int(round((max_scale - min_scale) / COARSE_SCALE_STEP)), 2)
    # try every scale and every angle
    for scale in np.linspace(min_scale, max_scale, steps + 1):
        for angle in range(0, 360, COARSE_ANGLE_STEP):
            match = MatchAtPose(small_img, templ, templ_mask, scale * COARSE_RESOLUTION, angle)
            if match is not None:
                coarse.append((match[0], angle, scale))

    if not coarse:
        raise ValueError('Piece is too large to fit in the original image at any scale')

    # Refine the best few for the final best answer and positions with small angle and scale adjustments
    coarse.sort(reverse=True)
    print('  coarse search tried {} poses, best score {:.3f}; refining top {}'.format(
        len(coarse), coarse[0][0], REFINE_CANDIDATES), flush=True)
    best = None
    for _score, angle, scale in coarse[:REFINE_CANDIDATES]:
        match = Refine(img, templ, templ_mask, angle, scale, min_scale, max_scale)
        if best is None or match[0] > best[0]:
            best = match
    return best


def Refine(img, templ, templ_mask, angle, scale, min_scale, max_scale):
    """Step the angle and scale at full size while the score improves."""
    best = MatchAtPose(img, templ, templ_mask, scale, angle)
    if best is None:
        best = (-1.0, (0, 0), None, None)
    improved = True
    # keep improving until it stops improving the score
    while improved:
        improved = False
        for d_angle, d_scale in ((FINE_ANGLE_STEP, 0), (-FINE_ANGLE_STEP, 0),
                                 (0, SCALE_STEP), (0, -SCALE_STEP)):
            new_angle = (angle + d_angle) % 360
            new_scale = round(scale + d_scale, 2)
            if not min_scale - 1e-9 <= new_scale <= max_scale + 1e-9:
                continue
            match = MatchAtPose(img, templ, templ_mask, new_scale, new_angle)
            if match is not None and match[0] > best[0]:
                best, angle, scale = match, new_angle, new_scale
                improved = True
                break
    return best + (angle, scale)


def Rotate(image, angle, interpolation=cv.INTER_LINEAR):
    """Rotate counterclockwise by angle degrees, growing the canvas so nothing is cut off."""
    h, w = image.shape[:2]
    M = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(np.ceil(h * sin + w * cos)), int(np.ceil(h * cos + w * sin))
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return cv.warpAffine(image, M, (new_w, new_h), flags=interpolation,
                         borderMode=cv.BORDER_CONSTANT, borderValue=0)


def MatchAtPose(img, templ, templ_mask, scale, angle):
    """
    Match a piece against the original at a single scale and rotation,
    comparing only the piece's own pixels (templ_mask from BackgroundMask).

    Returns:
        (score, top-left location, transformed piece, transformed mask), or
        None if the transformed piece doesn't fit inside the original
    """
    if scale <= 0:
        return None
    resized = cv.resize(templ, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    rotated = Rotate(resized, angle)
    h, w = rotated.shape[:2]
    if h > img.shape[0] or w > img.shape[1]:
        return None

    # The mask turns with the piece, so the black corners added by rotating
    # are left out as well. Its outermost pixel is dropped because resizing and
    # rotating blend the piece's edge with the black background there.
    mask = cv.resize(templ_mask, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
    mask = cv.erode(Rotate(mask, angle, cv.INTER_NEAREST), np.ones((3, 3), np.uint8))
    if not mask.any():
        return None

    # template matching
    result = cv.matchTemplate(img, rotated, cv.TM_CCOEFF_NORMED, None, mask)
    result[~np.isfinite(result)] = -1

    # Find the best match
    _minVal, maxVal, _minLoc, maxLoc = cv.minMaxLoc(result)

    return maxVal, maxLoc, rotated, mask


def AssignCells(cell_scores, rows, cols):
    """
    Greedily give each cell to the piece that scores highest in it, so that no
    two pieces end up in the same place.
    """
    candidates = []
    for i, score in enumerate(cell_scores):
        for r in range(rows):
            for c in range(cols):
                candidates.append((score[r, c], i, (r, c)))
    candidates.sort(reverse=True)

    placements = {}
    taken = set()
    for _score, i, cell in candidates:
        if i in placements or cell in taken:
            continue
        placements[i] = cell
        taken.add(cell)
    return placements


if __name__ == "__main__":
    main(sys.argv[1:])
