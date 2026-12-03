# EE513_Project2
Build an image processing pipeline

## Project 2: an image signal processor from raw

```bash
uv sync --group learning                 # PyTorch, onnxruntime, torchmetrics (a bare `uv sync` removes them)
uv run python project2.py                # every implemented part, on the committed sample_data/ (the one command)
uv run python project2.py --part0        # demosaicing rescored against the averaged-burst reference
uv run python project2.py --data full    # the full capture set in images/ (not in the repo); writes results2.json
uv run python project2.py --data full --calibrate   # dark frames, flat fields, PTC -> calibration/ (committed)
uv run python project2.py --data full --part-b      # train the DnCNN (minutes) -> models/ (committed), score it
uv run python project2.py --part-b                  # sample run: loads models/dncnn_bayer_vst.pt if present
uv run python project2.py --data full --part-c      # ONNX + MPS latency, full-frame timing, detector on 20 scenes
uv run python project2.py --part-c                  # sample run: the committed frame APC_0689
uv run pytest                            # the test suite; synthetic data, no images needed
```

Defaults (image folders, the burst used as ground truth, measured black level and saturation) are
named constants at the top of [`project2.py`](project2.py); flags override them
(`uv run python project2.py --help`). Progress, open questions and the capture list live in
[`PROJECT2_TRACKER.md`](PROJECT2_TRACKER.md).

### Data in this repository

Following the course's guidance on data in git, the raw captures are not committed (`images/`
is in `.gitignore`). [`sample_data/`](sample_data/) holds enough to run everything:

- `still_life_set3_ISO2000_crop512_16frames.npy`: a 512 × 512 crop of 16 frames of the ISO 2000
  still-life burst, raw digital numbers (uint16), cropped so the tile is RGGB. Its `.json`
  sidecar records the source files, crop position, ISO, shutter and lens. It exercises the
  alignment, the averaging and the training.
- One detector scene as the phone wrote it: the DNG and its JPEG from the same shutter press.
  It covers the full-resolution pipeline and the detector stage.

`uv run python make_sample_data.py` rebuilds `sample_data/` from `images/`. A default
(sample) run writes to `output/project2/sample/` and never touches `results2.json`, which holds
the numbers measured on the full set with `--data full`.

### The capture set

All frames: iPhone 16 Pro Max, 1× main camera (24 mm equivalent, ƒ/1.78), Adobe Lightroom
(iOS) DNG, the same camera calibrated in Project 1.

<!-- Paste output/project2/capture_inventory.md here (written by make_sample_data.py) and fill in
     the last column. -->
