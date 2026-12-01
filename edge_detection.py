import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt


def detect_pieces(image_path, show=True):
    """Find the pieces in a photo and save them; returns the folder they were saved to."""
    img = cv2.imread(image_path)
    if img is None:
        sys.exit(f"could not read image: {image_path}")
    # cv2.imshow("Original Image", img)

    # color masking
    bg_color = np.mean(img[0:100, 0:100], axis=(0, 1))
    # we assume that all pieces will be within the view of the photo and not partially covered by the border, thus clear to use the corner patch
    # show how big the box is that is used to calculate the background color
    # cv2.rectangle(img, (0, 0), (100, 100), (0, 255, 0), 2)
    # cv2.imshow("Original Image", img)

    # print("background colour (BGR):", bg_color)

    dist = np.linalg.norm(img - bg_color, axis=2)

    # far from background = piece
    T = 190
    piece_mask = (dist > T).astype(np.uint8) * 255

    # close: fill gaps on the pieces that are considered missing
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(piece_mask, cv2.MORPH_CLOSE, kernel)
    # cv2.imshow("Closed mask", closed)

    # open: remove small specks in the background
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_mask = cv2.morphologyEx(closed, cv2.MORPH_OPEN, small_kernel)
    # cv2.imshow("Clean mask", clean_mask)

    # find contours
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # remove any small blobs found
    AREA_THRESHOLD = 40000
    pieces = [c for c in contours if cv2.contourArea(c) > AREA_THRESHOLD]
    print("pieces found:", len(pieces))

    if show:
        cv2.imshow("Piece mask", piece_mask)

        # draw the outlines on a copy of the original
        outlined = img.copy()
        cv2.drawContours(outlined, pieces, -1, (0, 0, 255), 2)
        cv2.imshow("Filtered outlines", outlined)

        # mask containing only the kept pieces (filled, specks removed)
        filtered_mask = np.zeros_like(clean_mask)
        cv2.drawContours(filtered_mask, pieces, -1, 255, -1)
        cv2.imshow("Filtered mask", filtered_mask)

        # wait key destroy all windows
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # distribution of contour areas (log scale: specks are tiny, pieces are huge)
        areas = [cv2.contourArea(c) for c in contours]
        print("kept areas (sorted):", sorted(int(a) for a in areas if a > AREA_THRESHOLD))
        plt.hist(areas, bins=np.logspace(0, np.log10(max(areas) + 1), 50))
        plt.xscale("log")
        plt.axvline(AREA_THRESHOLD, color="red", label="AREA_THRESHOLD")
        plt.xlabel("contour area (pixels)")
        plt.ylabel("count")
        plt.legend()
        plt.show()

    # draw bounding boxes, crop it out of the original image and black out
    # everything that isn't this piece (background and any neighbouring piece)
    # make image sub folder so output images dont overwrite each other
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join("detected_pieces", image_name)
    os.makedirs(out_dir, exist_ok=True)
    for i, contour in enumerate(pieces):
        x, y, w, h = cv2.boundingRect(contour)
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        piece_crop = img[y:y + h, x:x + w].copy()
        piece_crop[mask[y:y + h, x:x + w] == 0] = 0
        # cv2.imshow(f"Piece {i + 1}", piece_crop)
        # save each cropped piece to a file
        cv2.imwrite(os.path.join(out_dir, f"piece_{i + 1}.png"), piece_crop)
    print("saved to:", out_dir)
    return out_dir


if __name__ == "__main__":
    # image path from the terminal: python edge_detection.py <image_path>
    if len(sys.argv) != 2:
        sys.exit("usage: python edge_detection.py <image_path>")
    detect_pieces(sys.argv[1])
