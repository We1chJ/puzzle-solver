import glob
import os
import sys
import time

import cv2 as cv
import numpy as np

## [global_variables]
image_window = "Source Image"
solved_window = "Solved Puzzle (features)"
SOLVED_PATH = "solved_features.png"

# Instead of trying every scale and angle, SIFT finds distinctive points
# (corners, blobs, line ends) in the piece and the original and pairs up the
# ones that look alike. One rotation + scale + shift is then fitted to the
# pairs that agree (RANSAC), which gives the piece's pose in a single step.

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
## [global_variables]


def main(argv, show=True):

    if len(argv) < 2:
        print('Not enough parameters')
        print('Usage:\nfeature_matching.py <original_image> <pieces_dir> [<rows> <cols>]')
        return -1

    ## [load_image]
    img = cv.imread(argv[0], cv.IMREAD_COLOR)
    piece_paths = sorted(glob.glob(os.path.join(argv[1], "piece_*.png")))
    rows, cols = (int(argv[2]), int(argv[3])) if len(argv) > 3 else (2, 3)

    if img is None or not piece_paths:
        print('Can\'t read the original image or find any pieces')
        return -1
    ## [load_image]
    print('Loaded original {} ({} x {}), {} pieces from {}, grid {} rows x {} cols'.format(
        argv[0], img.shape[1], img.shape[0], len(piece_paths), argv[1], rows, cols), flush=True)

    placements, solved = Solve(img, piece_paths, rows, cols)

    for path, (row, col, angle) in placements.items():
        print('{}: row {}, col {}, rotated {} deg'.format(os.path.basename(path), row, col, angle))

    cv.imwrite(SOLVED_PATH, solved)
    print('Solved puzzle saved to', SOLVED_PATH)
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


def Solve(img, piece_paths, rows, cols):
    """
    Find the grid cell of every piece and assemble the solved puzzle.

    Returns:
        placements: {piece path: (row, col, rotation in degrees)}, for the
            pieces that matched; pieces with too few features are left out
        solved: the pieces pasted where they belong, the same size as img
    """
    height, width = img.shape[:2]
    cell_h, cell_w = height / rows, width / cols
    solved = np.zeros_like(img)

    sift = cv.SIFT_create()
    matcher = cv.BFMatcher(cv.NORM_L2)

    # The original's features are found once and reused for every piece
    print('Finding features in the original...', flush=True)
    img_kp, img_desc = sift.detectAndCompute(cv.cvtColor(img, cv.COLOR_BGR2GRAY), None)
    print('  {} features'.format(len(img_kp)), flush=True)

    overlaps, angles, found_paths = [], [], []
    for i, path in enumerate(piece_paths):
        name = os.path.basename(path)
        print('[{}/{}] {}: matching...'.format(i + 1, len(piece_paths), name), flush=True)
        start = time.time()

        templ = cv.imread(path, cv.IMREAD_COLOR)
        templ_mask = BackgroundMask(templ)
        M, n_features, n_good, n_inliers = MatchPiece(sift, matcher, img_kp, img_desc, templ, templ_mask)
        print('  {} features, {} good pairs, {} agree on one pose ({:.1f}s)'.format(
            n_features, n_good, n_inliers, time.time() - start), flush=True)
        if M is None:
            print('  Warning: fewer than {} pairs agree, piece skipped'.format(MIN_INLIERS), flush=True)
            continue

        # M maps piece pixels onto the original: [[s*cos, -s*sin, tx], [s*sin, s*cos, ty]]
        # (image y points down, so the angle is turned into counterclockwise degrees)
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        angle = int(round(np.degrees(np.arctan2(-M[1, 0], M[0, 0])))) % 360
        h, w = templ.shape[:2]
        cx, cy = M @ np.array([w / 2, h / 2, 1.0])
        print('  rotated {} deg, scale {:.2f}, centre at ({:.0f}, {:.0f})'.format(angle, scale, cx, cy), flush=True)

        # Move the piece and its mask into the original's frame, and paste only
        # the piece's own pixels, so neighbouring tabs and holes interlock
        footprint = cv.warpAffine(templ_mask, M, (width, height), flags=cv.INTER_NEAREST)
        placed = cv.warpAffine(templ, M, (width, height))
        solved[footprint > 0] = placed[footprint > 0]

        overlaps.append(CellOverlap(footprint, rows, cols, cell_h, cell_w))
        angles.append(angle)
        found_paths.append(path)

    # Give each cell to one piece, taking the most confident matches first
    print('Placing {} matched pieces into the grid'.format(len(found_paths)), flush=True)
    cells = AssignCells(overlaps, rows, cols)
    placements = {found_paths[i]: cell + (angles[i],) for i, cell in cells.items()}
    return placements, solved


def MatchPiece(sift, matcher, img_kp, img_desc, templ, templ_mask):
    """
    Find the rotation + scale + shift that maps the piece onto the original.

    Returns:
        (M, number of piece features, number of good pairs, number of pairs
        that agree on M); M is a 2x3 matrix, or None if too few pairs agree
    """
    kp, desc = sift.detectAndCompute(cv.cvtColor(templ, cv.COLOR_BGR2GRAY), templ_mask)
    if desc is None or len(kp) < 2:
        return None, len(kp), 0, 0

    # For each piece feature, its two closest features in the original
    pairs = matcher.knnMatch(desc, img_desc, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO_TEST * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None, len(kp), len(good), 0

    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([img_kp[m.trainIdx].pt for m in good])
    # "Partial" affine = rotation, uniform scale and shift only (no skew),
    # which is all a flat piece lying on a table can do
    M, inliers = cv.estimateAffinePartial2D(src, dst, method=cv.RANSAC,
                                            ransacReprojThreshold=RANSAC_THRESHOLD)
    n_inliers = 0 if inliers is None else int(inliers.sum())
    if M is None or n_inliers < MIN_INLIERS:
        return None, len(kp), len(good), n_inliers
    return M, len(kp), len(good), n_inliers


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


def CellOverlap(footprint, rows, cols, cell_h, cell_w):
    """
    How much of the placed piece (a mask the size of the original) falls in
    each grid cell. The tabs of a piece stick out into its neighbours, so the
    cell with the most overlap is the one the piece's body sits in.
    """
    overlap = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            cell = footprint[int(r * cell_h):int((r + 1) * cell_h), int(c * cell_w):int((c + 1) * cell_w)]
            overlap[r, c] = np.count_nonzero(cell) / cell.size
    return overlap


def AssignCells(cell_overlaps, rows, cols):
    """
    Greedily give each cell to the piece that overlaps it most, so that no two
    pieces end up in the same place.
    """
    candidates = []
    for i, overlap in enumerate(cell_overlaps):
        for r in range(rows):
            for c in range(cols):
                candidates.append((overlap[r, c], i, (r, c)))
    candidates.sort(reverse=True)

    placements = {}
    taken = set()
    for _overlap, i, cell in candidates:
        if i in placements or cell in taken:
            continue
        placements[i] = cell
        taken.add(cell)
    return placements


if __name__ == "__main__":
    main(sys.argv[1:])
