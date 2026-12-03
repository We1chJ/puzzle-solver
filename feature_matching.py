import glob
import os
import sys
import time

import cv2 as cv
import numpy as np

import preprocessing

## [global_variables]
image_window = "Source Image"
solved_window = "Solved Puzzle (features)"
SOLVED_PATH = "solved_features.png"

# Compared to template matching which tries all angles and scales, feature matching uses SIFT to find distinctive points
# (corners, blobs, line ends) in the piece and the original and pairs up the
# ones that look alike. One rotation + scale + shift is then fitted to the
# pairs that agree (RANSAC), which gives the piece's pose in a single step.
# Each piece is matched against every box of the original (saved by
# preprocessing.py); its score for a box is how many pairs agree on one pose
# there, and each box then goes to one piece, highest scores first.

# Lowe's ratio test: keep a pair only if its best match is clearly better
# than the second best (lower = stricter)
RATIO_TEST = 0.75

# A piece is only placed if at least this many pairs agree on its pose
MIN_INLIERS = 6

# How far (in pixels of the original) a pair may land from the fitted pose
# and still count as agreeing
RANSAC_THRESHOLD = 5.0

# Pixels this dark in a cropped piece are background left over from masking,
# but only where they connect to the edge of the image: dark print inside the
# piece is always kept
BACKGROUND_THRESHOLD = 10

# Inside a small box, RANSAC can "fit" a pose that shrinks the whole piece to a
# dot: when many piece features pair with the same few box features, they all
# land within RANSAC_THRESHOLD of it and count as agreeing. A real fit makes the
# piece about cell-sized (a bit more, with its tabs), so a pose is only kept if
# the placed piece's longer side is between these multiples of a cell's
MIN_SIZE_TO_CELL = 0.7
MAX_SIZE_TO_CELL = 2.0
## [global_variables]


def main(argv, show=True, solved_path=SOLVED_PATH):

    if len(argv) != 5:
        print('Wrong number of parameters')
        print('Usage:\nfeature_matching.py <original_image> <boxes_dir> <pieces_dir> <rows> <cols>')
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

    placements, solved = Solve(img, boxes, piece_paths, rows, cols)

    for path, (row, col, angle) in placements.items():
        print('{}: row {}, col {}, rotated {} deg'.format(os.path.basename(path), row, col, angle))

    cv.imwrite(solved_path, solved)
    print('Solved puzzle saved to', solved_path)
    if not show:
        return 0
    print('Showing results, press any key in an image window to exit', flush=True)

    ## [imshow]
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
    ## [imshow]

    ## [wait_key]
    cv.waitKey(0)
    return 0
    ## [wait_key]


def Solve(img, boxes, piece_paths, rows, cols):
    """
    Score every piece against every box, give each box to one piece and
    assemble the solved puzzle.

    Returns:
        placements: {piece path: (row, col, rotation in degrees)}, for the
            pieces that got a box they match in; the others are left out
        solved: the pieces pasted where they belong, the same size as img
    """
    height, width = img.shape[:2]
    bounds = preprocessing.box_bounds(width, height, cols, rows)
    cell_size = max(width // cols, height // rows)
    solved = np.zeros_like(img)

    sift = cv.SIFT_create()
    matcher = cv.BFMatcher(cv.NORM_L2)

    # Each box's features are found once and reused for every piece
    print('Finding features in {} boxes...'.format(len(boxes)), flush=True)
    # sift call
    box_features = [sift.detectAndCompute(cv.cvtColor(b, cv.COLOR_BGR2GRAY), None) for b in boxes]

    templs, masks, scores, poses = [], [], [], []

    # try every piece
    for i, path in enumerate(piece_paths):
        print('[{}/{}] {}: matching against every box...'.format(
            i + 1, len(piece_paths), os.path.basename(path)), flush=True)
        start = time.time()
        templ = cv.imread(path, cv.IMREAD_COLOR)
        templ_mask = BackgroundMask(templ)


        kp, desc = sift.detectAndCompute(cv.cvtColor(templ, cv.COLOR_BGR2GRAY), templ_mask)

        # score[r, c] = pairs that agree on one pose in box (r, c), 0 if too few
        score = np.zeros((rows, cols))
        pose = {}

        # match with every box from original image
        for (box_kp, box_desc), (r, c, x1, y1, _x2, _y2) in zip(box_features, bounds):
            M, n_inliers = MatchPiece(matcher, kp, desc, box_kp, box_desc)
            if M is None:
                continue
            placed_size = max(templ.shape[:2]) * float(np.hypot(M[0, 0], M[1, 0]))

            # throw away if the size is too small or too big
            if MIN_SIZE_TO_CELL <= placed_size / cell_size <= MAX_SIZE_TO_CELL:
                M[:, 2] += (x1, y1)  # box coordinates -> original coordinates
                score[r, c] = n_inliers
                pose[(r, c)] = M

                
        if score.max() > 0:
            best_r, best_c = np.unravel_index(score.argmax(), score.shape)
            print('  best box row {}, col {}: {} pairs agree ({:.1f}s)'.format(
                best_r, best_c, int(score.max()), time.time() - start), flush=True)
        else:
            print('  no box has {} or more pairs agreeing ({:.1f}s)'.format(
                MIN_INLIERS, time.time() - start), flush=True)

        templs.append(templ)
        masks.append(templ_mask)
        scores.append(score)
        poses.append(pose)

    # Give each box to one piece, taking the highest scores first
    print('Placing {} pieces into the grid'.format(len(piece_paths)), flush=True)
    cells = AssignCells(scores, rows, cols)

    placements = {}
    for i, cell in cells.items():
        M = poses[i].get(cell)
        if M is None:
            print('  Warning: {} got row {}, col {} but too few pairs agree there, piece skipped'.format(
                os.path.basename(piece_paths[i]), cell[0], cell[1]), flush=True)
            continue
        # Move the piece and its mask into the original's frame, paste the masket piece
        footprint = cv.warpAffine(masks[i], M, (width, height), flags=cv.INTER_NEAREST)
        placed = cv.warpAffine(templs[i], M, (width, height))
        solved[footprint > 0] = placed[footprint > 0]

        angle = int(round(np.degrees(np.arctan2(-M[1, 0], M[0, 0])))) % 360
        placements[piece_paths[i]] = cell + (angle,)
    return placements, solved


def MatchPiece(matcher, kp, desc, box_kp, box_desc):
    """
    Find the rotation + scale + shift that maps the piece onto one box.

    Returns:
        (M, number of pairs that agree on M); M is a 2x3 matrix in the box's
        coordinates, or None if too few pairs agree
    """
    if desc is None or box_desc is None or len(kp) < 2 or len(box_kp) < 2:
        return None, 0

    # For each piece feature, its two closest features in the box
    pairs = matcher.knnMatch(desc, box_desc, k=2)
    # find all good feature matchings with enough confidence
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO_TEST * p[1].distance]
    # only proceed if there are enough matching features
    if len(good) < MIN_INLIERS:
        return None, 0

    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([box_kp[m.trainIdx].pt for m in good])
    # "Partial" affine = rotation, uniform scale and shift only (no skew),
    # which is all a flat piece lying on a table can do

    # finds the offset movement for the two piece to match 
    # uses RANSAC to find the overall single movement transformation
    M, inliers = cv.estimateAffinePartial2D(src, dst, method=cv.RANSAC,
                                            ransacReprojThreshold=RANSAC_THRESHOLD)
    n_inliers = 0 if inliers is None else int(inliers.sum())

    # only accept if enough pairs agree on the transformation M
    if M is None or n_inliers < MIN_INLIERS:
        return None, n_inliers
    return M, n_inliers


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
