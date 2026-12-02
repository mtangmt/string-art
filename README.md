# string-art

Turn a photo into a string-art portrait: black thread wound between pegs around a circular,
square or rectangular board. A Jupyter notebook lets you tune the photo and board, preview
the finished piece at any line count, and export the peg sequence to follow while stringing.

![workflow: photo → processed → importance map → simulated thread](docs/workflow.png)

## Features

- **Photo prep**: automatic background removal ([rembg](https://github.com/danielgatis/rembg)),
  zoom and position, brightness, contrast, gamma, local contrast (CLAHE) and sharpening.
- **Boards**: circle, square or rectangle, with any size and peg count. Pegs are evenly spaced
  around the edge, and lines along a rectangle's edge are skipped.
- **Face focus**: auto-detect the face (OpenCV) or place the ellipse yourself, then weight it
  so the solver spends thread there first. A feature-edge boost sharpens eyes, brows and lips.
- **Realistic preview**: thread is simulated at its real width, so a 25 cm board with 3,000
  lines looks as dark as it would in real life.
- **Line-count comparison**: one solve gives every smaller count for free (the greedy result
  for N lines starts with the result for any smaller N).
- **Explore variations**: a grid of variations around your settings. ♥ the ones you like and
  press *Next round*. Your picks are kept, and the rest are blends of them with less variety
  each round, so the grid narrows toward the look you want. *Use this* copies a variation
  into the main controls. Variations render in parallel (about 1 s for 9).
- **Sessions**: settings auto-save to `outputs/session/` and come back when you rerun the notebook.
- **Export**: `preview.png`, `sequence.txt` (rows of 10 to read while stringing),
  `sequence.csv`, a true-scale `pegs.svg` template for printing or CAD, and `settings.json`.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -m ipykernel install --user --name string-art --display-name "string-art (.venv)"
```

Open `string_art.ipynb` in VS Code or JupyterLab, pick the **string-art (.venv)** kernel,
and run the first cell.

`requirements.txt` is locked for Python 3.11 with manylinux2014 wheels (for older-glibc Linux
such as Amazon Linux 2). On macOS or newer Linux you can regenerate it with
`uv pip compile requirements.in -o requirements.txt`.

The first time you remove a background, rembg downloads its model (~180 MB) to `~/.u2net`.

## How it works

1. The photo is cropped to the board's shape, converted to grayscale and tone-adjusted.
2. Each pixel's darkness becomes a target thread *coverage*. Light through *n* threads
   that each cover fraction *c* of a pixel is about e^(−cn), so the target is −ln(1 − darkness).
3. Greedy solve: from the current peg, score every allowed line by how much it would
   reduce the weighted error along its path, draw the best one, and repeat.
   *Background penalty* trades clean light areas (1) against bold features (0).
4. The preview renders every line with antialiasing at its true width.

## Tips

- Use a front-facing photo with even light, and crop so the face fills most of the board.
- Remove the background. Dark backgrounds use up most of the thread.
- Local contrast at 2–3 is the most useful single adjustment.
- Detail is limited by board size ÷ thread width. Small boards (25 cm) top out around
  2,000–3,000 lines of 0.15 mm thread. Larger boards hold more lines and show finer detail.
- Keep peg spacing ≥ 3 mm so there's room to wind.

## Tests

```bash
.venv/bin/python -m pytest
```
