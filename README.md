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
uv run python project2.py --data full --part-b --n2n   # also train Noise2Noise on real frame pairs -> models/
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

### What I would do next: is it the noise model, or the scene?

On the full data, the Noise2Noise (N2N) DnCNN beat the supervised DnCNN at every ISO, by
+0.71 ± 0.15 dB (ISO 1000) to +3.00 ± 0.18 dB (ISO 80) in display PSNR, paired over the same
held-out frames. Both networks have the same architecture, training steps, seed and training ISOs
(200, 1000, 2000), and both work in the same variance-stabilized domain. Only the training data
differs:

- **Supervised:** clean detector scenes plus synthetic noise from my measured Poisson-Gaussian
  model (conversion gain and read noise). That model assumes *white* noise: independent pixels,
  a flat noise power spectrum.
- **N2N:** pairs of real noisy frames from windows of the still-life bursts, left and right of the
  test crop. No clean image, and no noise model: the network learns an *implicit* one from the
  frames themselves.

The real raw noise is not white. Neighboring pixels in the scene-free difference of two frames are
correlated by about +0.03 to +0.14. The sign matters: sharpening makes neighbor correlation
*negative* (an unsharp mask subtracts a blurred copy), while smoothing or interpolation makes it
*positive*. So the cause is some smoothing step in Lightroom's raw processing, not sharpening.

My explanation is that the supervised network never saw correlated noise, so it lets the
correlated part through, while N2N learned it from real frames. But a second explanation fits too:
**N2N trained on the same scene.** Its windows show the same lawn, grass and pine needles as the
test crop (no test pixel was used, but the texture is the same), while the supervised network
trained on unrelated detector scenes.

The pattern of the margins suggests scene match explains part of the win. N2N's lead is largest at
ISO 64 and 80 (+2.66 and +3.00 dB), where neither network trained and noise matters least, so
preserving texture matters most. It is smallest at ISO 1000 and 2000 (+0.71 and +1.26 dB), where
noise dominates. At ISO 1000, N2N's LPIPS is even slightly worse than the supervised network's
(0.042 vs. 0.039) while its PSNR is better.

Two checks would separate the explanations:

1. **Give both networks the same scene (the control).** Train the supervised network on the N2N
   windows: clean targets from each window's burst mean, plus synthetic Poisson-Gaussian noise
   from the same per-ISO model. Both networks would then know the lawn, and the only difference
   left would be white synthetic noise versus real noise.
   - If N2N still wins by about the same margin, the correlated-noise explanation stands on its own.
   - If the gap closes, the win was mostly scene match.
   - In between, the remaining gap measures the noise model's share.

2. **Look at what each network leaves behind.** For each method, compute the neighbor correlation
   (or the noise power spectrum) of its error, output minus truth, on the held-out pairs.
   - If the supervised network passes the correlated noise through, its error should show the same
     positive neighbor correlation as the raw noise.
   - N2N's error should be closer to white.

   This needs no training, only the outputs Part B already produces.

If check 1 points to the noise model, the natural fix for the supervised network is to train it on
synthetic noise with the measured correlation (white Poisson-Gaussian noise passed through a small
filter fitted to the measured autocorrelation), which keeps the advantages of a parametric model
while matching the real noise.
