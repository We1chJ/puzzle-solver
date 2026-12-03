import os
import sys
import cv2

# usage: python preprocessing.py <image_path> [cols rows]   (cols/rows default to 4 4)
OUTPUT_FOLDER = "boxed_images"       # where the box images are saved
SAVE_BOXES = True             # set False to skip writing files

# A piece's tabs stick out past its grid cell, so each box also takes this much
# of the surrounding picture on every side (as a fraction of the cell's width
# and height), stopping at the image's edges. The whole piece then fits inside
# its own box, which template matching needs.
BOX_MARGIN = 0.3


def box_bounds(width, height, cols, rows):
    """Where each box sits in an image of this size.

    Returns a list of (row, col, x1, y1, x2, y2), row by row from the top left.
    If the size doesn't divide evenly, the last row/column takes the extra pixels.
    """
    box_w = width // cols
    box_h = height // rows
    margin_x = int(BOX_MARGIN * box_w)
    margin_y = int(BOX_MARGIN * box_h)

    bounds = []
    for r in range(rows):
        for c in range(cols):
            x1 = c * box_w
            y1 = r * box_h
            x2 = width if c == cols - 1 else x1 + box_w
            y2 = height if r == rows - 1 else y1 + box_h
            bounds.append((r, c, max(0, x1 - margin_x), max(0, y1 - margin_y),
                           min(width, x2 + margin_x), min(height, y2 + margin_y)))
    return bounds


def split_into_grid(image, cols, rows):
    """Split an image into a rows x cols grid of boxes, each with BOX_MARGIN around it.

    Returns a list of (row, col, box_image), row by row from the top left.
    """
    height, width = image.shape[:2]
    return [(r, c, image[y1:y2, x1:x2].copy())
            for r, c, x1, y1, x2, y2 in box_bounds(width, height, cols, rows)]


def load_boxes(boxes_dir, cols, rows):
    """Read the boxes saved by make_boxes, row by row from the top left; None if any is missing."""
    boxes = [cv2.imread(os.path.join(boxes_dir, f"{r}{c}.jpg")) for r in range(rows) for c in range(cols)]
    return None if any(b is None for b in boxes) else boxes


def make_boxes(image_path, cols, rows):
    """Split the original picture into a grid of boxes and save them; returns the folder they were saved to."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    boxes = split_into_grid(image, cols, rows)

    # make image sub folder so output images dont overwrite each other
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join(OUTPUT_FOLDER, image_name)

    if SAVE_BOXES:
        os.makedirs(out_dir, exist_ok=True)
        for r, c, box in boxes:
            filename = os.path.join(out_dir, f"{r}{c}.jpg")
            cv2.imwrite(filename, box)

    print(f"Image size: {image.shape[1]} x {image.shape[0]}")
    print(f"Made {len(boxes)} boxes ({rows} rows x {cols} cols)")
    if SAVE_BOXES:
        print(f"Saved to: {out_dir}/")

    return out_dir


def main():
    if len(sys.argv) not in (2, 4):
        sys.exit("usage: python preprocessing.py <image_path> [cols rows]")
    cols, rows = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) == 4 else (4, 4)
    make_boxes(sys.argv[1], cols, rows)


if __name__ == "__main__":
    main()
