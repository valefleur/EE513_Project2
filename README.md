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
(`uv run python project2.py --help`). Progress and open questions live in
[`PROJECT2_TRACKER.md`](PROJECT2_TRACKER.md); every decision, check and failure found is in
[`DECISIONS_AND_VERIFICATION.md`](DECISIONS_AND_VERIFICATION.md).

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

<img width="500" alt="part0_crop_busiest" src="Figures/demo/apple_denoisers.png" />

_Figure 1. Various denoisers and their difference with the "clean" aligned burst on the fine detail
of the apple skin._

### Deployment and the detector (Part C)

- The trained network is exported to **ONNX** and timed on a full 12-megapixel frame on the CPU
  (onnxruntime) and the Apple GPU (PyTorch on MPS); the whole pipeline is timed stage by stage.
- A pretrained **Faster R-CNN** (COCO classes) runs at a fixed confidence threshold on each of 19
  scenes in several versions: the phone's JPEG, my pipeline, a minimal raw conversion, and my
  pipeline with one display stage removed. My versions are turned and cropped to exactly the
  JPEG's view first (the JPEGs are 16:9 crops of the 4:3 sensor).

## Results

All numbers are from [`results2.json`](results2.json) and the full-data log
[`misc/project2_full_data_output.txt`](misc/project2_full_data_output.txt) (full capture set,
± one standard error).

| Question                                                  | Measurement                            | Result                                        |
| :-------------------------------------------------------- | :------------------------------------- | :-------------------------------------------- |
| Demosaicing against the averaged 2 × 2 reference (Part 0) | PSNR, bilinear vs. MHC                 | 39.84 ± 0.71 vs. 39.77 ± 0.69 dB              |
| Same, with red and blue co-sited in the reference         | MHC − bilinear                         | +1.03 ± 0.05 dB                               |
| Black level moved after defects and shading (Part A)      | PSNR cost                              | 17.8 ± 0.6 dB                                 |
| White balance swapped with demosaicing                    | PSNR cost                              | 3.01 ± 0.13 dB                                |
| Sharpening moved first, before black level                | PSNR cost                              | 0.63 ± 0.03 dB                                |
| Denoising at ISO 2000 (Part B), display PSNR              | noisy / NLM / DnCNN                    | 29.27 ± 0.13 / 29.53 ± 0.14 / 30.42 ± 0.15 dB |
| Denoising at ISO 2000, SSIM                               | NLM / DnCNN                            | 0.907 ± 0.003 / 0.930 ± 0.002                 |
| Denoising at ISO 2000, LPIPS (lower is better)            | NLM / DnCNN                            | 0.047 ± 0.004 / 0.042 ± 0.002                 |
| Supervised DnCNN vs. non-local means, all five ISOs       | display PSNR, paired                   | ahead at every ISO, +0.89 to +1.22 dB         |
| Noise2Noise vs. supervised DnCNN, all five ISOs           | display PSNR, paired                   | ahead at every ISO, +0.68 to +0.90 dB         |
| Learned stage, 4030 × 3022 frame (Part C)                 | latency, CPU / Apple M1 GPU            | 1117 ± 27 / 191 ± 3 ms                        |
| Whole pipeline, 12 MP frame                               | time per frame                         | 2.71 ± 0.22 s; demosaicing 49%                |
| Detector, 19 scenes                                       | detections: phone / mine / raw minimal | 99 / 79 / 46                                  |
| Detector agreement with the phone JPEG                    | mine / raw minimal                     | 0.72 ± 0.06 / 0.47 ± 0.09                     |

### What the numbers say

#### The ground truth matters as much as the algorithm

Against the averaged 2 × 2 reference, Malvar-He-Cutler (MHC) demosaicing ties bilinear, which
contradicts the literature. The reason is the reference, not the algorithm: in each 2 × 2 block the
red and blue samples come from opposite corners, so at sharp edges the reference itself has a slight
color misregistration that MHC's cross-channel correction is penalized for. With red and blue moved
to the block center (co-sited), MHC comes out 1.03 dB ahead. A single frame as the reference is
worse still: its own noise makes up a fifth to a quarter of each score, and it ranks MHC last.

| Reference                                | Bilinear PSNR |     MHC PSNR |   MHC − bilinear | Bilinear SSIM | MHC SSIM | Noise share of MSE |
| :--------------------------------------- | ------------: | -----------: | ---------------: | ------------: | -------: | -----------------: |
| Averaged burst (20 frames), 2 × 2 blocks |  39.84 ± 0.71 | 39.77 ± 0.69 |     −0.08 ± 0.05 |        0.9678 |   0.9647 |                 1% |
| Averaged, red and blue co-sited          |  39.76 ± 0.71 | 40.79 ± 0.70 | **+1.03 ± 0.05** |        0.9668 |   0.9715 |               1–2% |
| Averaged, 2 × 2 box means                |  36.80 ± 0.57 | 38.12 ± 0.56 |     +1.32 ± 0.03 |        0.9320 |   0.9491 |                 0% |
| Single frame                             |  39.11 ± 0.64 | 38.81 ± 0.60 |     −0.30 ± 0.05 |        0.9573 |   0.9511 |             19–25% |

_PSNR in dB, linear light, 4-px margin; ± is the scene-sampling standard error over 6 × 8 tiles,
paired by tile for the difference. Noise share: the part of each method's error that the
reference's own noise accounts for._

<img width="500" alt="part0_crop_busiest" src="Figures/part0_crop_busiest.png" />

_Figure 2. The most detailed crop of the ISO 2000 still life, magnified: the averaged-burst
reference, bilinear demosaicing and MHC demosaicing of its re-mosaicked version. Fine, high-contrast
edges like these grass blades are where the two methods differ, and where the reference's own
red/blue misregistration matters._

#### Order matters, and the black level matters most

Subtracting the black level after shading correction costs about 18 dB, because the shading
correction amplifies the electronic offset by up to five times in the corners before it is removed.
The famous stage, demosaicing, is worth about 1 dB against the fair (co-sited) reference. White
balance after demosaicing leaves colored fringes on every grass blade (3 dB). Sharpening the raw
data first (0.6 dB) amplifies noise the denoiser then cannot remove. Two rows surprise: lens shading
is the second most expensive stage to skip (9.8 dB), and removing sharpening _improves_ the score
by 1 dB, because sharpening amplifies the noise the denoiser leaves behind.

| Stage             | Change                                         |    PSNR (dB) |  SSIM |     Cost (dB) | Clean input (dB) |
| :---------------- | :--------------------------------------------- | -----------: | ----: | ------------: | ---------------: |
| Correct pipeline  | none (baseline)                                | 26.43 ± 0.19 | 0.800 |             — |             58.8 |
| Black level       | moved after defect correction and lens shading |  8.64 ± 0.36 | 0.516 | +17.79 ± 0.59 |              8.7 |
| White balance     | swapped with demosaicing                       | 23.42 ± 0.18 | 0.754 |  +3.01 ± 0.13 |             27.2 |
| Sharpening        | moved first, before black level                | 25.80 ± 0.21 | 0.788 |  +0.63 ± 0.03 |             41.1 |
| Black level       | removed (pedestal left in)                     |  6.77 ± 0.12 | 0.345 | +19.66 ± 0.14 |              6.8 |
| Demosaicing       | bilinear instead of MHC                        | 23.92 ± 0.21 | 0.695 |  +2.51 ± 0.16 |             26.7 |
| Denoising (NLM)   | removed                                        | 24.63 ± 0.23 | 0.725 |  +1.80 ± 0.16 |        identical |
| Lens shading      | removed                                        | 16.61 ± 0.45 | 0.740 |  +9.81 ± 0.51 |             17.0 |
| Defect correction | removed                                        | 26.43 ± 0.19 | 0.800 |  +0.00 ± 0.00 |             58.3 |
| Sharpening        | removed                                        | 27.39 ± 0.19 | 0.820 |  −0.96 ± 0.04 |             36.0 |

_Display sRGB, 8-px margin. Truth: the correct pipeline without denoising on the mean of 19 aligned
frames; test: one other frame, same exposure for every row. Cost: baseline PSNR minus the row's,
paired by tile (positive = the correct pipeline is better). Clean input: the same pipeline run on
the noise-free mean, which separates a change's effect on the image itself from its interaction
with noise. Because the truth is the correct pipeline's own output, the demosaicing and
white-balance rows are partly scored for differing from it; Part 0 is the unbiased demosaicing
comparison. The truth's own residual noise caps any row at about 38 dB._

<img width="500" alt="partA_ablation_crops" src="Figures/partA_ablation_crops.png" />

_Figure 3. The same crop of the ISO 2000 still life through the truth, the correct pipeline and
every ablation in the table above, all at the same exposure, so a change in brightness counts as
an error. The rows that cost the most (black level, lens shading) are the ones that change the
picture most visibly; the sharpening rows differ only in their grain._

<img width="1000" alt="partA_shading_maps" src="Figures/partA_shading_maps.png" />

_Figure 4. Lens shading measured from 8 flat fields at ISO 200, per Bayer channel, each relative to
its own center (left four), and the color shading R/G and B/G (right two). The lens passes only
about 21% of the center's light to the corners, in every channel alike, so color shading is under
a few percent; correcting it multiplies corner pixels, and their noise, by about five._

#### A camera's ISO is not just a gain knob

Pure analog gain would make the conversion gain K rise in proportion to ISO. Up to about ISO 430
the camera does raise its analog gain (K rises, though more slowly than ISO); above that, the DNG
files carry a _BaselineExposure_ tag (1.21 EV at ISO 1000, 2.21 EV at
ISO 2000) that tells the raw converter to brighten the image, and the raw numbers themselves stop
getting brighter. So K at ISO 2000 is 2.34 DN per electron, not the 7.9 that scaling Project 1's
ISO 64 value would predict, and the read noise referred to electrons falls from 2.9 e⁻ at ISO 64 to
1.5 e⁻ at ISO 2000, the usual benefit of amplifying before the analog-to-digital converter.

|  ISO | K, burst fit (DN/e⁻) | Read noise (e⁻) | BaselineExposure (EV) | Analog ISO | K if ISO were pure gain (DN/e⁻) |
| ---: | -------------------: | --------------: | --------------------: | ---------: | ------------------------------: |
|   64 |        0.634 ± 0.020 |     2.91 ± 0.09 |                  0.00 |         64 |                           0.253 |
|   80 |        0.673 ± 0.018 |     2.88 ± 0.08 |                  0.01 |         79 |                           0.317 |
|  200 |        1.088 ± 0.004 |     2.24 ± 0.01 |                  0.02 |        197 |                           0.791 |
| 1000 |        2.093 ± 0.012 |     1.72 ± 0.01 |                  1.21 |        432 |                           3.956 |
| 2000 |        2.341 ± 0.007 |     1.55 ± 0.00 |                  2.21 |        432 |                           7.912 |

_K: the slope of variance against signal, one never-scored burst frame against the mean of the
others, with the read-noise floor fixed from the dark frames. Analog ISO = ISO / 2^BaselineExposure.
Pure-gain K: Project 1's ISO 64 value (0.2532 DN/e⁻) × ISO / 64._

<img width="500" alt="noise_iso_K_vs_iso" src="Figures/noise_iso_K_vs_iso.png" />

_Figure 5. Conversion gain against ISO on log axes: the burst fits per pixel and from block means,
the camera's own DNG noise profile, and the dashed line pure analog gain would follow. The
measurements flatten above about ISO 430, where BaselineExposure takes over, while the line keeps
rising. They also sit above the line at low ISO (2× at ISO 64), which the block-mean fits suggest is
partly the noise correlation below._

#### The raw noise is not white

The cleanest test is a pair of flat fields (no scene, no alignment): subtract one from the other and
correlate each pixel with its neighbors. Horizontal and vertical neighbors are uncorrelated (+0.001,
+0.002), but diagonal neighbors, which in the RGGB mosaic pair the two greens or red with blue, are
correlated by +0.10, and same-color neighbors two pixels apart are slightly anticorrelated (−0.02 to
−0.03). Pixel-independent Poisson-Gaussian noise would give zero everywhere. Some step in
Lightroom's raw processing, or crosstalk on the sensor itself, couples the pixels, and the faint
same-color anticorrelation is the signature of a mild sharpening.

#### A small network beats a good classical denoiser, and real noise beats a model of it

The supervised DnCNN beats non-local means at every ISO, by 0.9 to 1.2 dB in display PSNR, with
better SSIM and LPIPS too, and its lead is largest at ISO 64 and 80, which it never trained on. The
Noise2Noise copy, which never saw a clean image, beats the supervised one at every ISO by 0.7 to
0.9 dB, and its lead grows with the noise. Its likely advantage is that it learned the real,
correlated noise from real frames, while the supervised network learned only the white synthetic
noise of the Poisson-Gaussian model. (A second explanation, that Noise2Noise trained on the same
scene, is discussed under "What I would do next".)

One more pattern is worth a look: on the linear raw planes, the supervised DnCNN scores slightly
_below_ the noisy input at ISO 200 and above, while Noise2Noise gains about 1 dB there. The display
score weights the shadows, which the sRGB tone curve stretches. One reading is that the supervised
network's win comes from the dark regions, while in the bright regions that dominate raw PSNR it
adds a small error of its own. This is untested; "What I would do next" describes the check.

|  ISO |        Noisy |          NLM |        DnCNN |          N2N |  DnCNN − NLM |  N2N − DnCNN |
| ---: | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: |
|   64 | 26.15 ± 0.16 | 27.09 ± 0.20 | 28.31 ± 0.20 | 28.99 ± 0.22 | +1.22 ± 0.04 | +0.68 ± 0.04 |
|   80 | 26.90 ± 0.27 | 27.64 ± 0.32 | 28.75 ± 0.30 | 29.49 ± 0.34 | +1.11 ± 0.05 | +0.74 ± 0.05 |
|  200 | 29.03 ± 0.23 | 29.29 ± 0.24 | 30.26 ± 0.25 | 31.12 ± 0.28 | +0.97 ± 0.05 | +0.86 ± 0.04 |
| 1000 | 29.73 ± 0.06 | 29.95 ± 0.07 | 30.89 ± 0.10 | 31.75 ± 0.12 | +0.94 ± 0.06 | +0.87 ± 0.04 |
| 2000 | 29.27 ± 0.13 | 29.53 ± 0.14 | 30.42 ± 0.15 | 31.32 ± 0.18 | +0.89 ± 0.05 | +0.90 ± 0.04 |

_Display PSNR in dB on real held-out frames: four frames per burst, each against the aligned mean of
the burst's other frames, through Part A's render without sharpening. ± combines the spread over
the four frames with the scene-sampling error over tiles; differences are paired. Both networks
trained at ISO 200, 1000 and 2000._

|  ISO | SSIM NLM | SSIM DnCNN | SSIM N2N | LPIPS NLM | LPIPS DnCNN | LPIPS N2N |
| ---: | -------: | ---------: | -------: | --------: | ----------: | --------: |
|   64 |    0.854 |      0.896 |    0.911 |     0.091 |       0.068 |     0.068 |
|   80 |    0.869 |      0.904 |    0.918 |     0.077 |       0.060 |     0.060 |
|  200 |    0.905 |      0.929 |    0.941 |     0.049 |       0.041 |     0.039 |
| 1000 |    0.913 |      0.936 |    0.946 |     0.045 |       0.037 |     0.035 |
| 2000 |    0.907 |      0.930 |    0.941 |     0.047 |       0.042 |     0.040 |

_SSIM (higher is better) and LPIPS (lower is better) on the same pairs; standard errors are 0.001
to 0.007, in `misc/project2_full_data_output.txt`. By LPIPS, the two networks tie at ISO 64 and 80._

<img width="500" alt="partB_crop_dncnn_loses" src="Figures/partB_crop_dncnn_loses.png" />

_Figure 6. ISO 2000: the crop where the DnCNN does worst against non-local means. Noisy frame, NLM,
DnCNN, the truth (mean of the other frames) and the DnCNN's error ×4. Its detail is judged
faithful by a high-pass test (88% of the truth's fine-scale energy, correlated with it) rather than
by eye: it loses detail slightly, but invents none._

<img width="500" alt="partB_crop_dncnn_wins" src="Figures/partB_crop_dncnn_wins.png" />

_Figure 7. ISO 2000: the crop where the DnCNN does best against non-local means, laid out as in
Figure 6. Also judged faithful (87% of the truth's fine-scale energy)._

<img width="500" alt="partB_training_loss" src="Figures/partB_training_loss.png" />
<img width="500" alt="partB_n2n_training_loss" src="Figures/partB_n2n_training_loss.png" />

_Figures 7 and 8. Training loss of the supervised DnCNN (left) and of the Noise2Noise copy (right),
3000 steps each, with the input's own noise variance (doing nothing) dashed. The Noise2Noise loss
sits higher by design: its target is noisy, and a target's own noise can't be learned away, so its
loss is no measure of how well it denoises._

#### The phone is about a thousand times faster

The learned stage takes 191 ms on the M1's GPU and 1.1 s on its CPU. The whole Python pipeline
takes 2.7 s per 12 MP frame, half of it demosaicing, against a few milliseconds on the phone's
fixed-function ISP.

| Learned stage, one 4030 × 3022 frame | Mean (ms) | SD (ms) |
| :----------------------------------- | --------: | ------: |
| onnxruntime, CPU (Apple M1, 8 cores) |      1117 |      27 |
| onnxruntime, Core ML                 |       351 |       5 |
| PyTorch, Apple GPU (MPS)             |       191 |       3 |

_10 runs each after one discarded warm-up run. The ONNX export matches PyTorch to 2.4 × 10⁻⁷,
float32's own rounding._

| Pipeline stage                               |        Mean (s) | Share |
| :------------------------------------------- | --------------: | ----: |
| Demosaicing (MHC)                            |            1.32 |   49% |
| Tone curve                                   |            0.65 |   24% |
| Denoising (DnCNN, GPU)                       |            0.36 |   13% |
| Sharpening                                   |            0.20 |    7% |
| Color matrix                                 |            0.10 |    4% |
| Black level, white balance, shading, defects |            0.07 |    3% |
| **Total**                                    | **2.71 ± 0.22** |  100% |

_Mean over the 19 detector scenes, full 12 MP frames._

#### A machine needs a proper image, not a beautiful one

My pipeline finds most of what the phone's JPEG finds (0.72 agreement) and far more than a minimal
raw conversion does (0.47). No single display stage (sharpening, the tone curve, the color matrix,
denoising) changes the detector's results beyond its uncertainty: what a machine needs is a
properly exposed, white-balanced, demosaiced image.

| Version                 | Detections | Mean confidence | Agreement with phone | Labeled classes found |
| :---------------------- | ---------: | --------------: | -------------------: | --------------------: |
| Phone JPEG              |         99 |   0.854 ± 0.024 |                    — |           0.76 ± 0.09 |
| My ISP                  |         79 |   0.851 ± 0.025 |        0.723 ± 0.058 |           0.74 ± 0.09 |
| Raw minimal             |         46 |   0.843 ± 0.034 |        0.468 ± 0.087 |           0.52 ± 0.11 |
| My ISP, no sharpening   |         76 |   0.850 ± 0.024 |        0.727 ± 0.057 |           0.74 ± 0.09 |
| My ISP, no tone curve   |         61 |   0.843 ± 0.032 |        0.668 ± 0.067 |           0.72 ± 0.10 |
| My ISP, no color matrix |         77 |   0.871 ± 0.024 |        0.773 ± 0.052 |           0.74 ± 0.09 |
| My ISP, no denoising    |         81 |   0.826 ± 0.022 |        0.684 ± 0.062 |           0.74 ± 0.09 |

_Faster R-CNN (ResNet-50 FPN v2, COCO weights) at confidence 0.5 on 19 scenes. Agreement:
2 × matches / (detections in both images), a match being the same class with IoU > 0.5, mean ± se
over scenes. Labeled classes found: the share of each scene's hand-labeled COCO classes detected.
Mean confidence: the mean of per-scene means; a version that finds only easy objects scores high,
so it does not rank the versions. No version is ground truth._

| Stage removed   | Agreement: with − without | Verdict | Labels found: with − without | Verdict |
| :-------------- | ------------------------: | :------ | ---------------------------: | :------ |
| Sharpening      |            −0.003 ± 0.006 | neutral |                  0.00 ± 0.00 | neutral |
| sRGB tone curve |            +0.055 ± 0.060 | neutral |                 +0.02 ± 0.06 | neutral |
| Color matrix    |            −0.049 ± 0.044 | neutral |                  0.00 ± 0.03 | neutral |
| Denoising       |            +0.039 ± 0.038 | neutral |                  0.00 ± 0.00 | neutral |

_My ISP minus my ISP without that stage, paired over scenes (removing the tone curve keeps the
exposure). "Helps" or "hurts" would need a difference more than two standard errors from zero._

<img width="500" alt="partC_detections_6" src="Figures/partC_detections_6.png" />

_Figure 8. Three of the 19 detector scenes (`APC_0895`, a bird; `APC_0897`, a teddy bear at an odd
angle; `APC_0898`, a cat; ISO 500 under LED light) as the phone's JPEG, my pipeline and the minimal
raw conversion show them, with every detection above 0.5. The minimal raw version, linear and so
much darker without a tone curve, finds fewer objects on this page (7 against my pipeline's 10 and the phone's 11)._

One scene, `APC_0836`, was removed from Part C because it was also one of the denoiser's training
frames. Removing it moved the agreement with the phone from 0.710 to 0.723, well within the
uncertainty.

## Capture log

Every frame: iPhone 16 Pro Max, 1× main camera (6.765 mm, 24 mm equivalent, ƒ/1.78), Adobe
Lightroom for iOS, DNG (with a JPEG from the same shutter press for the detector scenes), the same
camera calibrated in Project 1. Anyone reproducing this will shoot their own frames, so the
procedure matters more than the files.

| Set               | Folder (under `images/iPhone16/Lightroom/`)     |        Frames | ISO                     | Shutter          | What and how                                                                                                                                                                                                                                                                                                                                                                                                                              |
| :---------------- | :---------------------------------------------- | ------------: | :---------------------- | :--------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Still-life bursts | `Project2/Still-Life/stable/set5_ISO64`         |            26 | 64                      | 1/125 s          | Close-up of an autumn lawn: grass, pine needles, pine cones, leaves, a red apple, orange fungus. Tripod on a board (it had been sinking into the mud), static scene, overcast sky taken on 16th Nov. 2026 at 4 PM                                                                                                                                                                                                                         |
|                   | `…/set4_ISO80`                                  |            20 | 80                      | 1/125 s          | Same scene                                                                                                                                                                                                                                                                                                                                                                                                                                |
|                   | `…/set1_ISO200`                                 |            20 | 200                     | 1/125 s          | Same scene                                                                                                                                                                                                                                                                                                                                                                                                                                |
|                   | `…/set2_ISO1000`                                |            20 | 1000                    | 1/125 s          | Same scene                                                                                                                                                                                                                                                                                                                                                                                                                                |
|                   | `…/set3_ISO2000`                                |            20 | 2000                    | 1/125 s          | Same scene; the ground truth for Part 0 and Part A, and the committed sample. Chosen as ground truth because it was already used in HW7, and because measurement showed it was quiet enough: averaged over 20 frames, its leftover noise is 1% of each demosaicing method's error (Part 0) and caps the ablation at 38 dB against a 26 dB baseline (Part A). Its single frames are noisy enough to give the denoiser real work in Part A. |
| Drifting burst    | `Project2/Still-Life/unstable`                  |            30 | 200                     | 1/125 s          | Same scene before the board: the tripod was slowly sinking, more than 1 px of drift across the set. Not used in the reported results                                                                                                                                                                                                                                                                                                      |
| Dark frames       | `Project2/Dark_Frames/ISO{64,80,200,1000,2000}` |       12 each | 64, 80, 200, 1000, 2000 | 1/10 s           | Lens covered, current Lightroom raw profile                                                                                                                                                                                                                                                                                                                                                                                               |
| Flat fields       | `Project3/linearity`                            | 52 (26 pairs) | 200                     | 1/10000 - 1/2 s  | Uniformly lit white paper covering the lens pointed at an incandescent bulb, pairs at increasing exposure for the photon transfer curve; one unpaired frame removed                                                                                                                                                                                                                                                                       |
| Detector scenes   | `Project2/Detector_Scenes`                      |  43 (19 used) | 250 – 10000             | 1/10000 – 1/15 s | Everyday scenes with COCO objects (cars, cups, cats, birds, a laptop, a person, …) under LED (10), fluorescent (5), cloudy daylight (3) and incandescent (1) light; several at night, noisy, over-exposed or at odd angles. Choices and labels in [`misc/detector_scenes.csv`](misc/detector_scenes.csv)                                                                                                                                  |
| Project 1 charts  | (Project 1 repository)                          |               |                         |                  | ColorChecker under six lights, for the white balance gains and color matrices                                                                                                                                                                                                                                                                                                                                                             |

**Capture settings.** The Lightroom camera was in Professional mode with HDR off, ISO and shutter
set by hand. Lightroom saves a JPEG by default; each DNG was exported with its DNG option. The
develop settings Lightroom writes into the DNG, read with `exiftool`
([`misc/lightroom_settings.csv`](misc/lightroom_settings.csv)), are the same in all 291 DNGs used in
Projects 2 and 3:

- Adobe Standard camera profile (Adobe Color look), process version 15.4, custom white balance.
- Sharpening, luminance and color noise reduction all 0; lens profile corrections off; no
  Enhance or Super Resolution.
- A crop to the middle 75% of the height (top 0.125, bottom 0.875): the 16:9 framing of the
  phone's JPEGs. The exceptions are seven detector scenes shot with digital zoom (`APC_0856`–`0858`,
  `0860`–`0862`, `0865`), whose crops are tighter; Part C finds each JPEG's framing by template
  matching, which covers these too.

These are rendering instructions. They don't change the raw data stored in the DNG, which is what
this pipeline reads, so it ignores them. The phone's JPEG, by contrast, is tagged as already
vignette-corrected.

**Why ISO 2000 for the ground truth.** It was already used in Homework 7, and Part 0 measured that
its 20-frame mean is quiet enough: the mean's leftover noise is 1% of each demosaicer's error and
caps any Part A score at 38.0 dB, against a 26.4 dB baseline. Its single frames, meanwhile, are
noisy enough to give the denoiser real work.

## What I would do next

### Is it the noise model, or the scene?

On the full data, the Noise2Noise (N2N) DnCNN beat the supervised DnCNN at every ISO, by
+0.68 ± 0.04 dB (ISO 64) to +0.90 ± 0.04 dB (ISO 2000) in display PSNR, paired over the same
held-out frames. Both networks have the same architecture, training steps, seed and training ISOs
(200, 1000, 2000), and both work in the same variance-stabilized domain. Only the training data
differs:

- **Supervised:** clean detector scenes plus synthetic noise from my measured Poisson-Gaussian
  model (conversion gain and read noise). That model assumes _white_ noise: independent pixels,
  a flat noise power spectrum.
- **N2N:** pairs of real noisy frames from windows of the still-life bursts, left and right of the
  test crop. No clean image, and no noise model: the network learns an _implicit_ one from the
  frames themselves.

The real raw noise is not white (see "The raw noise is not white" above): diagonal neighbors in the
mosaic are correlated by about +0.10, and same-color neighbors two pixels apart are slightly
anticorrelated.

My explanation is that the supervised network never saw correlated noise, so it lets the
correlated part through, while N2N learned it from real frames. But a second explanation fits too:
**N2N trained on the same scene.** Its windows show the same lawn, grass and pine needles as the
test crop (no test pixel was used, but the texture is the same), while the supervised network
trained on unrelated detector scenes.

The pattern of the margins now leans toward the noise model. N2N's lead grows with the noise, from
+0.68 dB at ISO 64 to +0.90 dB at ISO 2000, which is what a better model of the noise would do; a
scene-match advantage would show most where noise matters least, at low ISO, where by LPIPS the
two networks tie. An earlier run, which aligned frames with bilinear interpolation, showed the
opposite pattern and larger margins (+0.7 to +3.0 dB, largest at low ISO). Bilinear interpolation
smooths the noise of every resampled frame, including the averaged truths, so part of that earlier
pattern came from the measurement itself; aligning with an all-pass Fourier shift removed it. The
lesson cuts both ways: the conclusion moved when the measurement improved, so the checks below
are still worth running.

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
   - If the supervised network passes the correlated noise through, its error should show the
     same diagonal correlation as the raw noise.
   - N2N's error should be closer to white.

   This needs no training, only the outputs Part B already produces.

If check 1 points to the noise model, the natural fix for the supervised network is to train it on
synthetic noise with the measured correlation (white Poisson-Gaussian noise passed through a small
filter fitted to the measured autocorrelation), which keeps the advantages of a parametric model
while matching the real noise.

### Where does the supervised network lose in raw PSNR?

An unknown from Part B: at ISO 200, 1000 and 2000 the supervised DnCNN scores _below_ the noisy
frame in raw PSNR (by 0.27, 0.49 and 0.45 dB), yet about 1.2 dB _above_ it in display PSNR.
Noise2Noise is above the noisy frame on both scores (by 0.6 to 0.9 dB in raw PSNR). A denoiser
that makes the raw data worse but the picture better needs an explanation.

The two scores weight brightness very differently:

- **Raw PSNR** is computed on linear data. Shot noise grows with the signal (variance = a·x + b),
  so the brightest pixels carry the largest errors and dominate the mean squared error. It is
  mostly a score of the highlights.
- **Display PSNR** is computed after the sRGB tone curve, which stretches the shadows and
  compresses the highlights. It is mostly a score of the dark and middle tones.

My hypothesis is that the supervised network denoises the shadows well and adds a small error of
its own in the bright regions, such as softened texture or a slight brightness bias. That would
point back at its training noise: the synthetic white noise matches the real noise least where
the signal, and so the shot noise and its correlation, is largest.

**The check:** group the pixels of every scored frame into 8 to 10 bins by the truth's brightness,
and in each bin compute the mean squared error of the noisy frame, NLM, the DnCNN and Noise2Noise,
with the same frame-and-tile uncertainty as the rest of Part B.

- If the DnCNN is below the noisy frame in the dark bins and above it in the bright bins, the
  hypothesis holds, and the next question is which of the two errors it is (a per-bin mean error
  separates a brightness bias from lost texture).
- If it is worse in every bin, or the crossover is somewhere unexpected, the hypothesis is wrong
  and the explanation lies elsewhere.

Like check 2 above, this needs no training, only the outputs Part B already produces.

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
  made the project's decisions;
  [`DECISIONS_AND_VERIFICATION.md`](DECISIONS_AND_VERIFICATION.md) records each decision with its
  reason and the alternative rejected.
- I reviewed all code and generated text, including this README, before committing it. Claude
  delivered its work as patches; I ran the tests locally, ran every part on the full capture set,
  and gave feedback iteratively as the project progressed. Several bugs were found that way, and
  several numbers were questioned until they were explained or corrected.
- Periodically I instructed additional, separate Claude agents to review the algorithms for
  validity and mathematical accuracy. Their findings (R1–R13 in the tracker's "Theory review") were
  checked against the code and the data; the required ones were fixed or answered, and the optional
  ones are listed with their status.

**How the work was checked** (details in
[`DECISIONS_AND_VERIFICATION.md`](DECISIONS_AND_VERIFICATION.md)):

- **Against independent implementations.** Each stage was tested against code it doesn't share:
  HW4's quarter-resolution reference, color-science for the color transform, torchvision for box
  IoU, the COCO class list and AlexNet's input limit, PyTorch in float64 for the ONNX export, and
  Project 1's photon transfer fit for the noise model.
- **Against analytic results.** Noise of a burst mean against σ/√N, synthetic noise against its
  model's mean and variance, SSIM against its closed form on a flat field, uncertainty propagation
  against Monte Carlo draws, and a gain estimate against the predicted regression-dilution bias.
- **Invariance tests, the two kinds the assignment suggests** (a constant image reproduced
  exactly; idempotence where a stage should be idempotent):
  - Bilinear and MHC demosaicing of a flat color return it exactly, to 1e-15 and 1e-14, border
    included, on even- and odd-sized images (`tests/test_demosaic.py`).
  - The pipeline's demosaic stage does the same on four flat Bayer planes, to 1e-6
    (`tests/test_isp.py`).
  - An 18% gray in raw counts through black level, white balance, demosaicing, the color matrix and
    the tone curve comes out at the analytic sRGB value, to 1e-5.
  - Defect correction restores planted hot and dead pixels (two of them adjacent), changes nothing
    else, and a second pass changes nothing: it is idempotent.
  - The unsharp mask passes a constant unchanged, which is why sharpening before the black level
    scores the same as sharpening right after it in the ablation.

  Two gaps remain. Denoising is left out of the uniform-gray test, and no test checks that non-local
  means leaves a flat input flat; the full-data ablation shows it indirectly (58.8 dB on noise-free
  input). And the pipeline-level demosaic test checks only the interior, 4 px from the border; the
  demosaicing routines themselves are tested border included.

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
- **Failures written down.** `DECISIONS_AND_VERIFICATION.md` keeps a running list of every mistake found, including
  Claude's (a threshold that was statistically right and physically wrong, a dropped covariance
  term, a misleading docstring claim, a test built on a wrong assumption), how each was caught and
  how it was fixed.
- **Privacy.** Printed paths are relative, so committed logs carry no personal paths.

The remaining doubts, things neither of us could settle from the data, are listed under "Still
unsure" in [`DECISIONS_AND_VERIFICATION.md`](DECISIONS_AND_VERIFICATION.md).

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
