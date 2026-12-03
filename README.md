# puzzle-solver

## Setup

Tested with Python 3.13.

`pip install -r requirements.txt`

`torch`, `torchvision` and `segment-anything` are only needed for `edge_detection_sam.py`. The first time it runs, it downloads the SAM model (~375 MB) into `models/`; this folder is gitignored, so it is not part of the repo.

## Usage

To run the whole pipeline (SAM + feature matching by default):
`python run_pipeline.py <pieces_photo> <original_image> <rows> <cols> [--detector sam|threshold] [--matcher feature|template] [--show]`

Each run saves its solved image as `solved/<pieces_photo>-<original_image>-<detector>-<matcher>-<rows>x<cols>.png`.

Or run each step on its own:

`python edge_detection.py <image_path>`

or

`python edge_detection_sam.py <image_path>`


Cut the original into boxes (both matchers need these; note preprocessing takes cols before rows):
`python preprocessing.py <original_image> <cols> <rows>`

To run template matching:
`python template_matching.py <original_image> boxed_images/<original_name> <pieces_dir> <rows> <cols>`

To run feature matching:
`python feature_matching.py <original_image> boxed_images/<original_name> <pieces_dir> <rows> <cols>`

# Writeup

Talk about different params

the scopes of lightings and other factors of the input iamges

template vs. feature macthing

optimization on template matching and feature matching performance


colors vs. not colored

clear background vs. ambiguous simliar color background