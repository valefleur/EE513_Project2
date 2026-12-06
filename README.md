# EE 513 Project 2: An Image Signal Processor From Raw

A phone camera never shows you what its sensor recorded. Between the shutter press and the JPEG,
an _image signal processor_ (ISP) subtracts the sensor's black level, fixes dead pixels, corrects
the lens's darkening corners, balances the color of the light, fills in two missing colors at every
pixel, removes noise, maps the colors to a display standard, brightens the shadows and sharpens the
edges. This project builds that whole chain from scratch in Python, for the iPhone 16 Pro Max I
calibrated in Project 1, and then asks three questions about it:

1. **Does the order of the stages matter, and how much?** Each stage is moved or removed in turn,
   and the damage is measured against a ground truth built from the camera itself.
2. **Can a small neural network beat a good classical denoiser on real photographs?** A 6-layer
   DnCNN, trained on synthetic noise from my measured noise model, is compared with non-local means
   on real burst frames it never saw. A second copy is trained on pairs of real noisy frames
   (Noise2Noise), with no clean images at all.
3. **Does a better-looking picture help a machine?** A pretrained object detector looks at my
   pipeline's output, the phone's own JPEG and a bare-minimum raw conversion of the same 19 scenes.

Everything is measured with an uncertainty, every stage is tested against an independent
implementation or an analytic result, and the one-command run below reproduces it all on a small
committed sample of the data.

> ✏️ Notes to myself are marked ✏️ (things to fill in or refresh), 📊 (a figure the code makes
> that would illustrate a point) and 📋 (a table the code makes). Remove the markers once done.

## Quick start

```bash
uv sync --group learning                 # PyTorch, onnxruntime, torchmetrics (a bare `uv sync` removes them)
uv run python project2.py                # THE ONE COMMAND: every part, on the committed sample_data/
uv run pytest                            # the test suite; synthetic data, no images needed
```

The one command runs calibration-dependent stages from the committed `calibration/`, loads the
committed models from `models/`, writes everything to `output/project2/sample/`, and never touches
`results2.json`. On a laptop it takes a few minutes.

More commands, for the full capture set (which lives in `images/`, not in the repository):

```bash
uv run python project2.py --part0        # demosaicing rescored against the averaged-burst reference
uv run python project2.py --data full    # the full capture set in images/ (not in the repo); writes results2.json
uv run python project2.py --data full --calibrate   # dark frames, flat fields, PTC -> calibration/ (committed)
uv run python project2.py --data full --part-b      # train the DnCNN (minutes) -> models/ (committed), score it
uv run python project2.py --part-b                  # sample run: loads models/dncnn_bayer_vst.pt if present
uv run python project2.py --data full --part-b --n2n   # also train Noise2Noise on real frame pairs -> models/
uv run python project2.py --data full --part-c      # ONNX + MPS latency, full-frame timing, detector on 19 scenes
uv run python project2.py --part-c                  # sample run: the committed frame APC_0689
```

Defaults (image folders, the burst used as ground truth, measured black level and saturation) are
named constants at the top of [`project2.py`](project2.py); flags override them
(`uv run python project2.py --help`). Progress, decisions, verification and open questions live in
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
the numbers measured on the full set with `--data full`. The camera constants measured from the
full set (black levels, defective pixels, lens shading, noise model) are committed in
`calibration/`, and the trained networks (PyTorch and ONNX) in `models/`.

## The problem

A raw file is not a picture. It is a grid of 12-bit numbers, one per pixel, each measuring the
light behind one red, green or blue filter (the Bayer pattern), on top of an electronic offset,
with noise that grows with brightness, corners darker than the center, and a color balance set by
the light in the room rather than by the scene. Turning it into an image means undoing each of
those, in an order that matters: white balance before or after filling in the missing colors gives
different edges, and subtracting the black level after correcting the corners amplifies the offset
along with the light.

Judging an ISP needs a reference, and none exists for free. A JPEG from the phone is someone else's
choices; a demosaiced image as "truth" has already had colors invented. So the ground truth here
comes from the camera itself: **a burst of 20 or more frames of a static scene on a tripod**,
aligned and averaged, whose noise is about √20 ≈ 4.5 times lower than a single frame's, and whose
2 × 2 blocks give a reference in which no color is interpolated.

## The method

### The pipeline (Part A)

```
raw DN ─► black level ─► defective pixels ─► lens shading ─► white balance ─► denoise ─► demosaic
          (per channel,   (median of same-   (per Bayer      (Project 1       (NLM or     (Malvar-He-
           dark frames)    color neighbors)   channel)        gains)           DnCNN)      Cutler)
       ─► color matrix ─► tone curve (sRGB) ─► unsharp mask ─► display image
          (Project 1 CCM,
           Bradford to D65)
```

- **Calibration from the camera, not the file tags.** Black level, read noise and hot pixels come
  from lens-capped dark frames at five ISOs; lens shading per Bayer channel from flat fields; the
  conversion gain and read noise from a photon transfer curve; white balance gains and the color
  matrix from Project 1's ColorChecker shots.
- **Denoising in the raw domain.** The denoiser runs on the four Bayer planes just before
  demosaicing, after a _variance-stabilizing transform_ (generalized Anscombe) built from the
  measured noise model, where the noise has the same spread at every brightness. This is the one
  place the Poisson-Gaussian model holds exactly; after demosaicing, the noise is mixed between
  neighbors and colors.
- **Everything from scratch** except OpenCV's non-local means kernel and PyTorch: the demosaicers
  (bilinear, Malvar-He-Cutler), the shading maps, the color transform, the tone curve.

### Ground truth and scoring (Part 0 and Part A)

- **Part 0** rescored Homework 5's demosaicing comparison against the averaged burst instead of a
  single frame, as the assignment asks.
- **Part A's ablation** runs the correct pipeline on the mean of the other frames (the truth) and
  the correct or altered pipeline on one frame (the test), with the same exposure for all, and
  reports each change's cost in dB.
- **Uncertainty everywhere.** One image has no repeats, so each PSNR and SSIM carries a
  _scene-sampling_ standard error over a 6 × 8 grid of tiles; differences between two methods are
  paired tile by tile, which cancels the difficulty they share.

### The learned denoiser (Part B and the ambition item)

- **Network:** Homework 7's small DnCNN (6 layers of 3 × 3 convolutions, 32 channels, residual),
  widened to take and return the four Bayer planes together.
- **Supervised training:** 48,000 patches from 19 low-ISO raw scenes that are not the test scene,
  each with fresh synthetic Poisson-Gaussian noise at ISO 200, 1000 or 2000 from the noise model
  measured on that ISO's burst.
- **Noise2Noise (ambition):** the same network trained on pairs of _real_ noisy frames from parts
  of the bursts that are never scored: input frame _i_, target frame _i_ + 1. No clean image is
  ever seen; with independent noise in the target, the network still learns the clean scene.
- **Testing:** on real held-out frames at all five ISOs, against the mean of the burst's other
  frames, with PSNR on the raw planes, and PSNR, SSIM and LPIPS on the display image.

### Deployment and the detector (Part C)

- The trained network is exported to **ONNX** and timed on a full 12-megapixel frame on the CPU
  (onnxruntime) and the Apple GPU (PyTorch on MPS); the whole pipeline is timed stage by stage.
- A pretrained **Faster R-CNN** (COCO classes) runs at a fixed confidence threshold on each of 19
  scenes in several versions: the phone's JPEG, my pipeline, a minimal raw conversion, and my
  pipeline with one display stage removed. My versions are turned and cropped to exactly the
  JPEG's view first (the JPEGs are 16:9 crops of the 4:3 sensor).

## Results

All numbers are from [`results2.json`](results2.json) (full capture set, ± one standard error).

> ✏️ Rerun `uv run python project2.py --data full` after the last code change, then refresh this
> table from `results2.json` and the logs in `misc/`.

| Question                                                   | Measurement                            | Result                                         |
| :--------------------------------------------------------- | :------------------------------------- | :--------------------------------------------- |
| Demosaicing, against the averaged 2 × 2 reference (Part 0) | PSNR, bilinear vs. MHC                 | 39.84 ± 0.71 vs. 39.77 ± 0.69 dB               |
| Black level moved after defects and shading (Part A)       | PSNR cost                              | 17.8 ± 0.6 dB                                  |
| White balance swapped with demosaicing                     | PSNR cost                              | 3.01 ± 0.13 dB                                 |
| Sharpening moved first, before black level                 | PSNR cost                              | 0.63 ± 0.03 dB                                 |
| Denoising at ISO 2000 (Part B), display PSNR               | noisy / NLM / DnCNN                    | 29.27 ± 0.13 / 29.53 ± 0.14 / 30.42 ± 0.15 dB  |
| Denoising at ISO 2000, SSIM                                | NLM / DnCNN                            | 0.907 ± 0.003 / 0.930 ± 0.002                  |
| Denoising at ISO 2000, LPIPS (lower is better)             | NLM / DnCNN                            | 0.047 ± 0.004 / 0.042 ± 0.002                  |
| Noise2Noise vs. supervised DnCNN                           | display PSNR, paired                   | ahead at every ISO, +0.7 to +3.0 dB ✏️ refresh |
| Learned stage, 4030 × 3022 frame (Part C)                  | latency, CPU / Apple M1 GPU            | 1170 ± 39 / 187 ± 2 ms                         |
| Whole pipeline, 12 MP frame                                | time per frame                         | 2.71 ± 0.22 s; demosaicing 49%                 |
| Detector, 19 scenes                                        | detections: phone / mine / raw minimal | 99 / 79 / 46                                   |
| Detector agreement with the phone JPEG                     | mine / raw minimal                     | 0.72 ± 0.06 / 0.47 ± 0.09                      |

### What the numbers say

**The ground truth matters as much as the algorithm.** Against the averaged 2 × 2 reference,
Malvar-He-Cutler (MHC) demosaicing ties bilinear, which contradicts the literature. The reason is
the reference, not the algorithm: in each 2 × 2 block the red and blue samples come from opposite
corners, so at sharp edges the reference itself has a slight color misregistration that MHC's
cross-channel correction is penalized for. With red and blue moved to the block center, MHC comes
out about 1 dB ahead.

> 📋 **Table to add:** `output/project2/part0/part0_demosaic_psnr_ssim.txt`, with the single-frame
> and co-sited rows. It shows the noise share of each score, and the ranking flipping with the
> reference.
>
> 📊 **Figure to add:** `output/project2/part0/part0_crop_busiest.png`, the most detailed crop
> under both demosaicers.

**Order matters, and the black level matters most.** Subtracting the black level after shading
correction costs about 18 dB, because the shading correction amplifies the electronic offset by up
to five times in the corners before it is removed. The famous stage, demosaicing, is worth about
0.1 dB against the unbiased Part 0 reference (bilinear vs. MHC). White balance after demosaicing leaves colored fringes on every grass
blade (3 dB). Sharpening the raw data first (0.6 dB) amplifies noise the denoiser then cannot
remove, which is one clue to what Lightroom's raw processing does to these files.

> 📊 **Figure to add:** `output/project2/partA/partA_ablation_crops.png`, the same crop under every
> ablation. The white-balance fringes and the black-level haze are visible at a glance.
>
> 📋 **Table to add:** `output/project2/partA/partA_ablation.txt`, the full ablation including
> "black level removed", "denoising removed" and "lens shading removed".
>
> 📊 **Figure to add:** `output/project2/calibration/partA_shading_maps.png`, the four channels'
> lens shading, falling to about 0.21 in the corners.

**A camera's ISO is not just a gain knob.** The conversion gain measured at ISO 2000 (2.34 DN per
electron) is far below what Project 1's ISO 64 value scaled by ISO would predict, and the read
noise in electrons falls as ISO rises: some of the "ISO" happens before the analog-to-digital
converter and some after.

> 📊 **Figure to add:** `output/project2/noise_iso/noise_iso_K_vs_iso.png`, conversion gain
> against ISO on log axes, next to the pure-gain line and the camera's own DNG noise profile.

**A small network beats a good classical denoiser, and real noise beats a model of it.** At ISO
2000 the supervised DnCNN beats non-local means by 0.9 dB, with better SSIM and LPIPS too; in the
earlier full run it led at all five ISOs, including 64 and 80, which it never trained on ✏️ refresh
the per-ISO margins from `partB_denoise.txt`. The Noise2Noise copy, which never saw a clean image, beats the
supervised one at every ISO. Its likely advantage is that real raw noise is not white: neighboring
pixels are correlated by about +0.03 to +0.14, a sign of a smoothing step in Lightroom's raw
processing, and the synthetic Poisson-Gaussian training noise has no such correlation. (A second
explanation, that Noise2Noise trained on the same scene, is discussed under "What I would do next".)

> 📋 **Table to add:** `output/project2/partB/partB_denoise.txt`, all five ISOs, with the
> DnCNN − NLM and N2N − DnCNN rows.
>
> 📊 **Figure to add:** `output/project2/partB/partB_crop_dncnn_loses.png` and
> `partB_crop_dncnn_wins.png`, where the network loses and wins most against NLM, each labeled
> faithful, erased or fabricated by a high-pass test rather than by eye.
>
> 📊 **Figure to add:** `output/project2/partB/partB_training_loss.png` next to
> `partB_n2n_training_loss.png`. Noise2Noise's loss sits higher by design: a noisy target's own
> noise can't be learned away.

**The phone is about a thousand times faster, and the detector mostly doesn't care how pretty the
picture is.** The learned stage takes 187 ms on the M1's GPU and 1.2 s on its CPU; the whole Python
pipeline takes 2.7 s per frame, dominated by demosaicing, against a few milliseconds on the phone's
fixed-function ISP. For the detector, my pipeline finds most of what the phone's JPEG finds (0.72
agreement), and far more than a minimal raw conversion does (0.47). No single display stage
(sharpening, the tone curve, the color matrix, denoising) makes a difference beyond its
uncertainty: what a machine needs is a properly exposed, white-balanced, demosaiced image, not a
beautiful one.

> 📊 **Figure to add:** `output/project2/partC/partC_detections.png`, three scenes as the phone,
> my pipeline and the minimal raw path show them, with the detector's boxes.
>
> 📋 **Table to add:** `output/project2/partC/partC_detector.txt`, and the stage-effect table from
> the Part C log (`partC_stage_effects.csv`).

One scene, `APC_0836`, was removed from Part C because it was also one of the denoiser's training
frames. Removing it moved the agreement with the phone from 0.710 to 0.723, well within the
uncertainty.

## Capture log

Every frame: iPhone 16 Pro Max, 1× main camera (6.765 mm, 24 mm equivalent, ƒ/1.78), Adobe
Lightroom for iOS, DNG (with a JPEG from the same shutter press for the detector scenes), the same
camera calibrated in Project 1. Anyone reproducing this will shoot their own frames, so the
procedure matters more than the files.

| Set               | Folder (under `images/iPhone16/Lightroom/`)     |        Frames | ISO                     | Shutter          | What and how                                                                                                                                                                                                                                                                                             |
| :---------------- | :---------------------------------------------- | ------------: | :---------------------- | :--------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Still-life bursts | `Project2/Still-Life/stable/set5_ISO64`         |            26 | 64                      | ✏️               | Close-up of an autumn lawn: grass, pine needles, pine cones, leaves, a red apple, orange fungus. Tripod on a board (it had been sinking into the mud), static scene, overcast sky ✏️ date and time                                                                                                       |
|                   | `…/set4_ISO80`                                  |            20 | 80                      | ✏️               | Same scene                                                                                                                                                                                                                                                                                               |
|                   | `…/set1_ISO200`                                 |            20 | 200                     | ✏️               | Same scene                                                                                                                                                                                                                                                                                               |
|                   | `…/set2_ISO1000`                                |            20 | 1000                    | ✏️               | Same scene                                                                                                                                                                                                                                                                                               |
|                   | `…/set3_ISO2000`                                |            20 | 2000                    | ✏️               | Same scene; the ground truth for Part 0 and Part A, and the committed sample crop                                                                                                                                                                                                                        |
| Drifting burst    | `Project2/Still-Life/unstable`                  |            ✏️ | ✏️                      | ✏️               | Same scene before the board: the tripod was slowly sinking, more than 1 px of drift across the set. Not used in the reported results                                                                                                                                                                     |
| Dark frames       | `Project2/Dark_Frames/ISO{64,80,200,1000,2000}` |       12 each | 64, 80, 200, 1000, 2000 | ✏️ 1/10 s?       | Lens covered, current Lightroom raw profile                                                                                                                                                                                                                                                              |
| Flat fields       | `Project3/linearity`                            | 52 (26 pairs) | 200                     | ✏️ range         | Uniformly lit white target ✏️ (what and how lit), pairs at increasing exposure for the photon transfer curve; one unpaired frame removed                                                                                                                                                                 |
| Detector scenes   | `Project2/Detector_Scenes`                      |  43 (19 used) | 250 – 10000             | 1/10000 – 1/15 s | Everyday scenes with COCO objects (cars, cups, cats, birds, a laptop, a person, …) under LED (10), fluorescent (5), cloudy daylight (3) and incandescent (1) light; several at night, noisy, over-exposed or at odd angles. Choices and labels in [`misc/detector_scenes.csv`](misc/detector_scenes.csv) |
| Project 1 charts  | (Project 1 repository)                          |               |                         |                  | ColorChecker under six lights, for the white balance gains and color matrices                                                                                                                                                                                                                            |

> ✏️ `uv run python make_sample_data.py --tables-only` writes `output/project2/capture_inventory.md`
> with every folder's exact frame counts, ISOs and shutter ranges; use it to fill the ✏️ cells.
>
> ✏️ Worth recording too: the Lightroom capture settings (raw profile, any "enhance" options, the
> 16:9 crop of the JPEGs), and why ISO 2000 was chosen for the ground-truth burst.

## What I would do next: is it the noise model, or the scene?

> ✏️ The per-ISO margins below come from the run before the Fourier-shift alignment change;
> refresh them from the next full Part B run.

On the full data, the Noise2Noise (N2N) DnCNN beat the supervised DnCNN at every ISO, by
+0.71 ± 0.15 dB (ISO 1000) to +3.00 ± 0.18 dB (ISO 80) in display PSNR, paired over the same
held-out frames. Both networks have the same architecture, training steps, seed and training ISOs
(200, 1000, 2000), and both work in the same variance-stabilized domain. Only the training data
differs:

- **Supervised:** clean detector scenes plus synthetic noise from my measured Poisson-Gaussian
  model (conversion gain and read noise). That model assumes _white_ noise: independent pixels,
  a flat noise power spectrum.
- **N2N:** pairs of real noisy frames from windows of the still-life bursts, left and right of the
  test crop. No clean image, and no noise model: the network learns an _implicit_ one from the
  frames themselves.

The real raw noise is not white. Neighboring pixels in the scene-free difference of two frames are
correlated by about +0.03 to +0.14. The sign matters: smoothing or interpolation makes neighbor
correlation _positive_ so the cause is some smoothing step in Lightroom's raw processing.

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

## How AI was used

**Model.** Claude (Anthropic), used through Claude's agentic coding environment; the sessions were
configured for Claude Opus 5.5 (`claude-opus-5-5`). Gemini used for additional research and learning.

**What Claude did:**

- **Wrote code:** the Project 2 pipeline, calibration, metrics, learned-denoiser and detector
  modules and `project2.py`, building on and reusing my Homework 4–7 and Project 1 code.
- **Wrote software tests:** about 360 unit and end-to-end tests, run on synthetic data so they
  need no images.
- **Wrote documentation:** this README, docstrings, and the working tracker
  ([`PROJECT2_TRACKER.md`](PROJECT2_TRACKER.md)).
- **Explained concepts:** for example the variance-stabilizing transform, uncertainty propagation,
  Noise2Noise, the COCO classes and what the sign of a noise correlation says about smoothing and
  sharpening.

**What I did:**

- I shot every capture, labeled the detector scenes, chose the scenes and the training ISOs, and
  made the project's decisions; the tracker records each decision with its reason and the
  alternative rejected.
- I reviewed all code and generated text, including this README, before committing it. Claude
  delivered its work as patches; I ran the tests locally, ran every part on the full capture set,
  and gave feedback iteratively as the project progressed. Several bugs were found that way, and
  several numbers were questioned until they were explained or corrected.
- Periodically I instructed additional, separate Claude agents to review the algorithms for
  validity and mathematical accuracy. Their findings (R1–R13 in the tracker's "Theory review") were
  checked against the code and the data; the required ones were fixed or answered, and the optional
  ones are listed with their status.

**How the work was checked** (details in the tracker's "Decisions and verification" section):

- **Against independent implementations.** Each stage was tested against code it doesn't share:
  HW4's quarter-resolution reference, color-science for the color transform, torchvision for box
  IoU, the COCO class list and AlexNet's input limit, PyTorch in float64 for the ONNX export, and
  Project 1's photon transfer fit for the noise model.
- **Against analytic results.** Noise of a burst mean against σ/√N, synthetic noise against its
  model's mean and variance, SSIM against its closed form on a flat field, uncertainty propagation
  against Monte Carlo draws, and a gain estimate against the predicted regression-dilution bias.
- **On synthetic data with known truth,** never tuning on the scored images: the non-local means
  strength, for example, was chosen on synthetic textures before any real frame was scored.
- **Regression tests that reproduce the bug first.** When a bug was found, its test was confirmed
  to fail on the old code before the fix was accepted.
- **Every patch applied and tested on a clean checkout** before delivery, and tests made
  independent of what happens to be committed in the repository (calibration, models).
- **Real-data output read line by line and cross-checked.** Numbers were compared between console
  logs, `results2.json` and earlier runs, against Project 1's measurements, and against physical
  expectations (√N scaling, positive conversion gain, a sensible ranking of methods). This is how
  the Part C cropping bug and a cache that silently lost detections were caught.
- **Looking at the images,** not only the numbers: crops, shading maps, detection boxes and
  training curves.
- **Failures written down.** The tracker keeps a running list of every mistake found, including
  Claude's (a threshold that was statistically right and physically wrong, a dropped covariance
  term, a misleading docstring claim, a test built on a wrong assumption), how each was caught and
  how it was fixed.
- **Privacy.** Printed paths are relative, so committed logs carry no personal paths.

The remaining doubts, things neither of us could settle from the data, are listed under "Still
unsure" in the tracker.

## Credits

The assignment, the 2 × 2 ground-truth construction, `psu_imaging.py` and the lecture code this
project builds on are Prof. James McNames' (EE 513 Image Formation and Computational Imaging,
Portland State University, Fall 2026). Code written with help from Claude (Anthropic); see
"How AI was used" above.

## Topics this project visits

**Image processing**

- The Bayer color filter array and RGGB phase handling
- Demosaicing: bilinear and Malvar-He-Cutler (gradient-corrected) interpolation
- Black-level subtraction, saturation and clipping in linear light
- Defective (hot, stuck, dead) pixel detection and median replacement
- Lens shading (vignetting) and color shading correction per Bayer channel
- White balance, and why it belongs before demosaicing
- Color correction matrices, chromatic adaptation (Bradford) and the CIE XYZ to sRGB transform
- Tone curves, exposure and the sRGB transfer function
- Unsharp masking
- Non-local means denoising
- Variance-stabilizing transforms (generalized Anscombe)
- Image registration by phase correlation, sub-pixel shifts and Fourier-domain resampling
- Burst averaging as a source of ground truth
- Template matching for cropping and alignment

**Learned imaging**

- DnCNN and residual (noise-predicting) networks
- Supervised training on synthetic noise vs. Noise2Noise training on real pairs
- Domain mismatch: a network fails on noise it has never seen
- Model export to ONNX, CPU vs. GPU inference, synchronization when timing a GPU
- Pretrained object detection (Faster R-CNN), the COCO dataset, IoU and detection matching

**Statistics and measurement**

- PSNR, SSIM and LPIPS, and what each one rewards
- Standard errors for a single image: scene-sampling uncertainty over tiles
- Paired comparisons and why they cancel shared variation
- Propagation of uncertainty, including the covariance of a fitted slope and intercept
- Robust estimators (median absolute deviation) and regression dilution
- Leave-one-out and half-split estimates of residual noise
- Ablation studies and confounds (is it the noise model or the scene?)
- Ground truth vs. reference: why no version of a photo is the truth

**Photography and sensor physics**

- Photon shot noise and the Poisson-Gaussian noise model
- Conversion gain, read noise and the photon transfer curve
- What ISO does in a phone camera (analog vs. digital gain)
- Dark frames, dark current and fixed-pattern noise
- Correlated noise and the noise power spectrum: white vs. colored noise
- Flat fields and relative illumination (cos⁴ falloff and vignetting)
- Raw files (DNG) vs. processed JPEGs, and what a raw converter like Lightroom changes
- Tripod technique, static scenes and burst capture
- Illuminants and color temperature (daylight, shade, fluorescent, LED, incandescent)
