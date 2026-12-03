import argparse

import preprocessing

# Runs the whole puzzle solver in one go:
#   1. find and crop the pieces in the photo of the scrambled pieces
#   2. cut the picture of the finished puzzle into a grid of boxes
#   3. match each piece against every box
# Each step is still its own script and can be run on its own (see README).
#
# usage: python run_pipeline.py <pieces_photo> <original_image> <rows> <cols>
#            [--detector sam|threshold] [--matcher feature|template] [--show]


def main():
    parser = argparse.ArgumentParser(description="Find the pieces in a photo and solve the puzzle.")
    parser.add_argument("pieces_photo", help="photo of the scrambled pieces")
    parser.add_argument("original_image", help="picture of the finished puzzle")
    parser.add_argument("rows", type=int, help="number of rows of pieces")
    parser.add_argument("cols", type=int, help="number of columns of pieces")
    parser.add_argument("--detector", choices=["sam", "threshold"], default="sam",
                        help="how to find the pieces: SAM model (default) or colour threshold")
    parser.add_argument("--matcher", choices=["feature", "template"], default="feature",
                        help="how to place the pieces: SIFT feature matching (default) or template matching")
    parser.add_argument("--show", action="store_true",
                        help="open each step's preview windows (press a key to continue)")
    args = parser.parse_args()

    # Imported here so that SAM's heavy libraries only load when SAM is used
    print("=== Step 1: finding pieces ({})".format(args.detector), flush=True)
    if args.detector == "sam":
        import edge_detection_sam as detector
    else:
        import edge_detection as detector
    pieces_dir = detector.detect_pieces(args.pieces_photo, show=args.show)

    print("=== Step 2: cutting the original into boxes", flush=True)
    boxes_dir = preprocessing.make_boxes(args.original_image, args.cols, args.rows)

    print("=== Step 3: matching pieces ({})".format(args.matcher), flush=True)
    if args.matcher == "feature":
        import feature_matching as matcher
    else:
        import template_matching as matcher
    return matcher.main([args.original_image, boxes_dir, pieces_dir, str(args.rows), str(args.cols)],
                        show=args.show)


if __name__ == "__main__":
    main()
