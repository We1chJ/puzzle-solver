# puzzle-solver

## Overview

Give it a photo of scattered jigsaw pieces and a picture of the finished puzzle, and it works out where each piece goes.

1. **Find the pieces** in the photo and cut each one out.
2. **Cut the finished picture** into a grid of boxes, one per piece.
3. **Match** each piece to a box, then paste the pieces together into a solved image.

## Setup

Tested with Python 3.13.

```bash
pip install -r requirements.txt
```

`torch`, `torchvision` and `segment-anything` are only needed for the SAM piece finder (the default). The first time it runs, it downloads the SAM model (~375 MB) into `models/`. That folder is not in the repo.

Run every command from the project folder, so the scripts can find `models/` and save their results in the right place.

## Usage

### Inputs

Each puzzle is a pair of images in its own folder under `inputs/`:

```
inputs/blackbg/blackbg_scrambled.jpg     photo of the scattered pieces
inputs/blackbg/blackbg_original.jpeg     picture of the finished puzzle
```

You also need the puzzle's grid size: how many rows and columns of pieces it has.

### Run everything

```bash
python run_pipeline.py <pieces_photo> <original_image> <rows> <cols>
```

Example (a 4 x 4 puzzle):

```bash
python run_pipeline.py inputs/blackbg/blackbg_scrambled.jpg inputs/blackbg/blackbg_original.jpeg 4 4
```

Options:

| Option | Choices | Default | What it changes |
|---|---|---|---|
| `--detector` | `sam`, `threshold` | `sam` | How pieces are found: the SAM AI model, or a simple colour threshold |
| `--matcher` | `feature`, `template` | `feature` | How pieces are matched: SIFT feature matching (fast), or template matching (slow) |
| `--show` | | off | Open a preview window after each step (press any key to continue) |

### Results

| Folder | What's in it |
|---|---|
| `detected_pieces_sam/<photo name>/` or `detected_pieces/<photo name>/` | Each piece cut out on a black background (`piece_1.png`, ...) |
| `boxed_images/<original name>/` | The finished picture cut into boxes (`<row><col>.jpg`) |
| `solved/` | The solved image, named after the inputs and methods, e.g. `blackbg_scrambled-blackbg_original-sam-feature-4x4.png` |

Pieces that can't be matched confidently are left out of the solved image.

### Run one step at a time

Useful for testing. Each step reads what the previous one saved.

```bash
# 1. Find the pieces (pick one)
python edge_detection_sam.py <pieces_photo>
python edge_detection.py <pieces_photo>

# 2. Cut the finished picture into boxes (note: columns before rows here)
python preprocessing.py <original_image> <cols> <rows>

# 3. Match (pick one)
python feature_matching.py <original_image> boxed_images/<original name> <pieces folder> <rows> <cols>
python template_matching.py <original_image> boxed_images/<original name> <pieces folder> <rows> <cols>
```

When run on their own, the matchers save to `solved_features.png` and `solved.png` (overwritten each time).

# Writeup

Talk about different params

the scopes of lightings and other factors of the input iamges

template vs. feature macthing

optimization on template matching and feature matching performance


colors vs. not colored

clear background vs. ambiguous simliar color background