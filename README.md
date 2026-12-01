# puzzle-solver

## Setup

Tested with Python 3.13.

`pip install -r requirements.txt`

`torch`, `torchvision` and `segment-anything` are only needed for `edge_detection_sam.py`. The first time it runs, it downloads the SAM model (~375 MB) into `models/`; this folder is gitignored, so it is not part of the repo.

## Usage

`python edge_detection.py <image_path>`

or

`python edge_detection_sam.py <image_path>`


`python preprocessing.py`

To run template matching:
`python template_matching.py <original_image> <pieces_dir> [<rows> <cols>]`

To run feature matching:
`python feature_matching.py <original_image> <pieces_dir> [<rows> <cols>]`

# Writeup

Talk about different params

the scopes of lightings and other factors of the input iamges

template vs. feature macthing

optimization on template matching and feature matching performance


