# Project 2 tracker: an [[Image Signal Processor]] from raw

Working document, committed with the code. Update the status column as work lands.

Requirements, labels and deliverables below paraphrase, and where in quotation marks quote,
Prof. James McNames, _Project 2: An Image Signal Processor From Raw_, EE 513, Portland State
University, Fall 2026 (Canvas), referred to as [[Project 2 assignment|the assignment]].

**Due Tue Dec 1, 2026, 5:00 pm.** 30 points, 15% of the grade. Camera: iPhone 16 Pro Max, 1× main
camera, Adobe Lightroom DNG (same as Project 1; `EXPECTED_LENS` / [[Lens ID assertion]] still applies).

Status: ✅ done · 🟡 started · ⬜ not started · ⏸ deferred.
Labels: **[req]** required by the assignment · **[opt]** optional, improves the grade or the
write-up · **[amb]** ambition points (3 pts; one solid item is enough).

---

## Critical path (two days left)

Ordered by dependency and by points. Do the **[req]** items in this order; skip **[opt]** until the
report draft exists.

1. ✅ Captures transferred to `images/iPhone16/Lightroom/Project2/`: bursts at five ISOs (plus
   the drifting `unstable/` set), detail scene, ~35 detector scenes as DNG + JPG pairs, and new
   dark frames at ISO 64 and 2000. Detector scenes labeled: 20 marked `use = y` (Q17).
2. ✅ `project2.py` skeleton and **Part 0**: [[Demosaicing]] rescored against the
   [[Burst averaging|averaged burst]], run on `set3_ISO2000` (numbers under Talking points).
   ✅ **Committed sample data** (Prof. McNames' data notes, below): `sample_data/` (21.3 MB)
   is committed, and the one command runs on it. Every part's output says which data it used.
3. ✅ **Part A**: the pipeline (`my_library/isp.py`), calibration (`my_library/calibration.py`) and
   [[Ablation study|ablation]] are written, tested, and run on the committed sample. **Your
   turn:** check the flat-field path (Q16), then run
   `uv run python project2.py --data full --calibrate --part-a` and commit `calibration/`.
   Then close the **[req]** rows of the [Theory review](#theory-review-nov-30-open-findings)
   (R1–R5) before the Part 0 and Part A numbers go into the report.
   ✅ Done (Dec 3 check): `calibration/` committed (shading, defects, dark frames, PTC), full-data
   ablation run, R1–R5 closed (R3 confirmed on the full frame: MHC − bilinear +1.02 ± 0.05 dB
   with R/B co-sited).
4. ✅ **Part B**: written, tested, and run on the committed sample (`my_library/learned.py`,
   `project2.run_part_b`). **Your turn:** `uv run python project2.py --data full --part-b`
   trains on your 19 low-ISO scenes (3000 steps, minutes on a Mac) and scores all five ISOs;
   commit `models/dncnn_bayer_vst.pt` (~170 KB) so sample runs reuse it. R1 is closed (analog
   gain stops near ISO 430); rerun with the corrected fit (frame 0, never resampled), which
   raises every per-burst K, so retrain (`--retrain`). ✅ Done (Dec 3 check): retrained on the full
   data, model committed, all five ISOs scored with LPIPS.
   4b. ✅ **The [[Noise2Noise]] ambition item** (3 of the 30 points): written, tested, and run on the
   committed sample. **Your turn:** `uv run python project2.py --data full --part-b --n2n`
   (loads the supervised model, trains only N2N, the same 3000 steps), then commit
   `models/dncnn_n2n.pt`. After that every Part B run scores it automatically. ✅ Done: N2N ahead
   at every ISO; follow-up checks written up in the README as future work. ✅ Retrained after the
   Fourier-alignment fix (R17, Dec 5): +0.68 to +0.90 dB, now growing with ISO.
5. 🟡 **Part C**: written, tested, and run on the committed frame with a stand-in detector (my
   sandbox can't download the weights). **Your turn:**
   `uv run python project2.py --data full --part-c > misc/project2_full_data_part-c_output.txt`
   on the Mac (MPS for the denoiser, the GPU timing and the detector). It saves after every scene
   and resumes, so an interruption costs one scene. Commit `models/dncnn_bayer_vst.onnx` (~170 KB).
   ✅ Run and committed (latency and timing are good). ⚠️ **Bug found in the Dec 3 check:** the
   phone JPEGs are 16:9 center crops of the 4:3 frame, and Part C squashed my versions to 16:9
   instead of cropping them (every scene printed "orientation match only -inf"). The detector
   numbers (agreement, detections, labels found, stage effects) must be redone after the fix;
   see the Part C table. ✅ Fixed in code (Dec 4); rerun `--data full --part-c` (stale cached
   scenes recompute on their own). ✅ Rerun Dec 5 on 19 scenes (a scene is reused from the cache
   only if its alignment method and detection count match, so every cached scene was aligned by
   `find_alignment`); numbers in the Part C rows.
6. 🟡 Report (3–5 pp), statement (1 p), README, video, PDF. README drafted (Dec 6): results
   tables and figure captions from the Dec 5 full run.

---

## Photo shoots

| #   | Capture                | Requirement                                                                                                                            | Status | Notes                                                                                                                                                                   |
| :-- | :--------------------- | :------------------------------------------------------------------------------------------------------------------------------------- | :----- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1a  | Burst, high ISO        | ≥ 16 raw frames, tripod, static scene, visibly noisy                                                                                   | ✅     | `Project2/Still-Life/stable/set3_ISO2000` (HW7)                                                                                                                         |
| 1b  | Bursts, low / mid ISO  | Same scene, more ISO settings across the range                                                                                         | ✅     | 20–25 frames each: `set5_ISO64`, `set4_ISO80`, `set1_ISO200`, `set2_ISO1000`, `set3_ISO2000` (Q2, Q12)                                                                  |
| 1c  | Burst, drifting        | Not required: a burst whose frames move                                                                                                | ✅     | `Project2/Still-Life/unstable/`: tripod sinking into mud, > 1 px drift over the set. Alignment stress test, and the [[Noise2Noise]] pairs if needed                     |
| 2   | Detail scene           | 1 raw at base ISO, fine high-contrast detail + a strongly saturated color                                                              | ✅     | Any frame of the ISO 64 still-life burst: grass, pine needles, pine cones, leaves, a **red apple**, **orange fungus** (Q6)                                              |
| 3   | Detector scenes        | 10–20 scenes, raw **and** phone JPEG from one press; people, cars, chairs, bottles, cups, laptops, dogs; some dim / backlit / high ISO | ✅     | ~35 DNG + JPG pairs (same file stem) in `Project2/Detector_Scenes/`, varied lighting, ISO, shutter and on-camera WB (Q11, Q13). Choosing 10–20 is Q15                   |
| 4   | Dark frames            | Lens-capped frames for the [[Hot pixels\|hot/stuck pixel]] map                                                                         | ✅     | `Project2/Dark_Frames/ISO64`, `ISO80`, `ISO200`, `ISO1000`, `ISO2000`: every burst ISO (R14), current Lightroom profile                                                 |
| —   | P1 calibration (reuse) | Black level, saturation, flat field, WB gains, CCM, K, read noise                                                                      | ✅     | Black, saturation, K, read noise: P1 `results.json`. CCMs: `misc/color_matrices.json`. Cloudy WB gains (HW4, 7 charts): R 2.706 ± 0.016, B 1.481 ± 0.012, G 1 (Q1, Q13) |
| amb | Ultra-wide set         | Flat field, ColorChecker, a burst on the 0.5× camera                                                                                   | ⏸      | Only if doing the ultra-wide ambition item                                                                                                                              |

---

## Prof. McNames' notes on data in the repository

Paraphrased from "Data vs. Code in git repos", Project 2 notes (Prof. James McNames, EE 513,
Fall 2026; not in the Canvas assignment text). He grades the PDF and may clone the repository,
but won't download the capture set.

- Don't commit every frame. A 16-frame raw burst is about 175 MB, and git keeps every version
  of every file forever, even after deletion.
- Commit "enough to run on":
  - one full raw frame (about 11 MB) for the full-resolution pipeline and the detector;
  - "a 512 by 512 crop of your 16 frames as a .npy file" (about 8 MB) for the alignment,
    averaging and training.
- "Your one-command reproduction should run on these, not on the full set."
- Keep the whole repository under 100 MB. Keep the capture folder in `.gitignore` from the start.
  ✅ `images` and `output` have been ignored since the first commit.
- Describe the full capture set in the README: camera, lens, ISO, shutter, frame counts and the
  subject. Anyone reproducing the work will shoot their own frames.
- Commit `results2.json`, the figures, and the ONNX model if it is under about 50 MB.

## Feedback for Prof. McNames

To pass on (course evaluation or office hours), in your words:

- Mentioning "COCO" in the project instructions would have given clear, actionable insight early
  on into the kinds of photos the detector stage needs. Even a mention in any of the lecture slides
  would have helped. Not all of us have studied neural networks and their history.
- Related, from labeling (`APC_0857` notes): COCO has "baseball bat" and "baseball glove" but no
  "baseball". A class list linked from the assignment would have shaped what got photographed.

## TODO

### Infrastructure

| Status | Label | Task                                                                                                                                                                                                                   | Reuse                                                                                                                                                           |
| :----- | :---- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ✅ | [req] | `project2.py`: one command, `--part0/--part-a/--part-b/--part-c`, constants at top | Layout of P1 `project1.py`. Calibration, Part 0, A, B (with N2N) and C all implemented |
| ✅     | [req] | `results2.json` writer validated against `misc/results2.template.json`; `[value, uncertainty]` pairs, `null` if not measured                                                                                           | P1 `my_library/results.py`, ported; `tests/test_results.py`                                                                                                     |
| ✅     | [req] | Persist calibration once so P2 never recomputes it                                                                                                                                                                     | `calibration/`: `p1_white_balance_gains.csv` (from HW4 05a), plus dark frames, defects, shading and PTC after `--calibrate`; CCMs in `misc/color_matrices.json` |
| ✅     | [req] | Committed sample data, and the one command runs on it: `--data sample` (default) reads `sample_data/` and writes to `output/project2/sample/`; `--data full` writes `results2.json`. Every part prints its data source | `my_library/sample_data.py`, `make_sample_data.py`; `sample_data/` = 16-frame crop + `APC_0689` DNG/JPG, 21.3 MB                                                |
| 🟡     | [req] | README capture-set description: camera, lens, ISO, shutter, frame counts, subject. Table and procedure in the README (Dec 6); still to fill: the ✏️ cells (dates, shutters, flat-field target, drifting burst), from `make_sample_data.py --tables-only`                                                                                                                                      | Table generated (`output/project2/capture_inventory.md`, also `.csv`); fill in "What it shows" and paste it under README "The capture set"                      |
| ✅     | [opt] | Printed paths are relative (no home directory in committed logs); tables stored with pandas as CSV                                                                                                                     | `report.rel`; Part 0 writes `part0_scores.csv`, `part0_frame_shifts.csv`; `tests/test_sample_data.py`                                                           |
| 🟡     | [req] | Commit the figures (`output/` is ignored and lives on Google Drive) and the ONNX model if < 50 MB. ONNX model ✅ (172 KB). 9 figures shown in the README as GitHub attachments with captions (Dec 6); `Figures/` holds no tracked file yet. Prof. McNames' notes ask for the figures in the repo: copy the PNGs into `Figures/` and point the README at them, or confirm attachments are enough                                                                                                                      | Copy the report's figures into a committed `figures/` folder                                                                                                    |
| ✅ | [req] | Repository under 100 MB at submission | `.git` 23 MB on Dec 3 (`du -sh .git`); check again at submission |
| ✅ | [req] | LaTeX tables to `.txt` under `output/project2/<part>/` | `my_library/latex_formatter.py`; every part writes its `part*_*.txt` tables |
| ✅     | [req] | README: problem, method, results table, one-command reproduction (`uv sync --group learning`, `uv run python project2.py`)                                                                                             | Done Dec 5–6: overview, How AI was used, Markdown results tables, figure captions, next steps. P1 README structure                                                                                                                                             |
| ✅     | [req] | Commit history over four weeks                                                                                                                                                                                         | HW5–HW7 branches already show it                                                                                                                                |
| ✅     | [opt] | [[Scene-sampling uncertainty]] for single-image metrics: tile standard error, paired difference                                                                                                                        | New `my_library/metrics.py`, tested against analytic results                                                                                                    |

### Theory review (Nov 30): open findings

An independent review of `project2.py`, `calibration.py` and `isp.py` for mathematical and
theoretical correctness (Claude, Anthropic). Verdict: the algorithms are the right ones, in the
right order, and the core math is implemented correctly (checks under Verification). The
findings below are in calibration statistics and in how some results are read. R1–R5 touch
reported numbers or are asked for by the assignment. The hot/stuck finding from the same review
was already fixed by the hot/warm split and is not repeated here.

| Status | Label | #   | Finding                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Fix or test                                                                                                                                                                                                                                                 | Reuse                                                                                                                                  |
| :----- | :---- | :-- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------- |
| ✅     | [req] | R1  | **Found: the analog gain stops at about ISO 430; above that the ISO is DNG BaselineExposure.** Per-pixel K (Part B fit, full data): 0.317, 0.344, 0.934, 1.824, 1.792 DN/e⁻ at ISO 64, 80, 200, 1000, 2000; the DNG NoiseProfile says 0.316, 0.403, 0.920, 1.935, 1.918. K stops rising between ISO 1000 and 2000. BaselineExposure is 0.00–0.02 EV up to ISO 200, then 1.21 and 2.21 EV: ISO / 2^BE = 432 at both high ISOs. The flat-field PTC (0.790 DN/e⁻ at ISO 200, equal to P1 scaled by ISO) × 432/200 predicts 1.71; measured 1.79–1.82, vendor 1.92–1.94. Hypothesis (b) of the first review, ISO above some level is not analog gain, holds. **Measurement fix:** Part B fitted the model on the last frame, which alignment had resampled (bilinear, noise variance × ((1−f)² + f²) per axis), so K read low (sample: 1.95 vs. 2.47 on frame 0; per frame 6–38% low). Now frame 0, never resampled, fits the model, and the scored frames are used as loaded with the truth moved onto them (`--shift-truth`, default; `--no-shift-truth` gives the old construction). **Whiteness** now also runs on the flat-field pairs (no scene, no resampling); on bursts, scene leftovers grow with block size and can mimic smoothing (ISO 64's K_k falls again at k = 16). **Your turn:** rerun `--data full --noise-iso --part-b` | (a) ✅ neighbor correlation. (b) ✅ block-mean K, bursts and flat pairs. (c) ✅ K vs. ISO with NoiseProfile, BaselineExposure, analog ISO. Report K(ISO) = 0.790 × min(ISO, 432)/200 DN/e⁻ (flat-field PTC × analog ISO), per-burst fits as the cross-check | `noise_iso.analog_iso`, `flat_pair_whiteness`; `learned.burst_pairs`, `truth_frames`; `burst.shift_to_frame`, `resampled_noise_factor` |
| ✅     | [req] | R2  | **Clean-input column is wrong wherever the order includes `denoise`.** `clean()` runs NLM on the 19-frame mean with the single-frame noise model, about √19 × too much noise. The baseline's 33.5 dB measures NLM over-smoothing a clean image, not "the change matters only through noise". Costs are unaffected **Fixed:** the clean runs get the noise model divided by n − 1. Sample: baseline clean 33.5 → 96.2 dB (NLM now leaves a clean input alone). Rerun the full set for the report numbers                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Pass `(a / (n − 1), b / (n − 1))` as the noise model for the clean runs                                                                                                                                                                                     | `project2.run_part_a`                                                                                                                  |
| ✅ | [req] | R3 | **MHC loses to bilinear on the clean reference** (−0.08 ± 0.05 dB, noise share 1%), so noise is not the cause. The MHC kernels match the paper tap for tap. Leading explanation: the 2×2 reference's R and B come from diagonally opposite sites, half a reference pixel apart, and G is a 2-tap average between them. Its channels are not co-sited and have different MTFs, so every edge carries a color-difference step: exactly what MHC's Laplacian correction assumes away. Decimation without anti-aliasing adds high-frequency content where the correction acts **Tested** (Part 0 now scores two more references). Sample: MHC − bilinear = +0.11 ± 0.07 dB on the 2×2 reference, **+0.99 ± 0.05 dB with R and B co-sited** (Fourier-shifted to the block center), +1.37 ± 0.07 dB on 2×2 box means. Co-siting alone moves the difference by +0.9 dB: the half-pixel R/B offset is what holds MHC back. **Your turn:** rerun `--data full --part0` and check the full frame flips too **Confirmed on the full frame (Dec 3):** MHC − bilinear = −0.08 ± 0.05 dB on the 2×2 reference, +1.02 ± 0.05 dB with R/B co-sited, +1.32 ± 0.03 dB on 2×2 box means. | Rescore on `dm.box_downsample(reference, 2)`: it halves the misregistration relative to the pixel and cuts aliasing. If MHC − bilinear turns positive, that's the explanation and a report paragraph | `dm.box_downsample`, `score_demosaicers` |
| ✅     | [req] | R4  | **Residual noise of the Part A truth is not reported** (the assignment asks for it) **Done:** half split of the leave-one-out truth into two independent halves, each through the truth pipeline. Sample: 6.71 DN raw, 0.0092 rms display, PSNR ceiling 40.70 ± 0.04 dB vs. baseline 27.55 dB, so the truth's noise is not what limits the scores. In the console, CSV and LaTeX caption                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Run the truth pipeline on `mean_even` and `mean_odd`; PSNR(even, odd) + 6.02 dB ≈ the ceiling set by the truth's own noise (first order, the pipeline is nonlinear)                                                                                         | `burst.average_burst_planes` halves                                                                                                    |
| ✅     | [req] | R5  | **Black-level uncertainty is ~100 × too small.** The per-pixel 12-frame means are quantized to 1/12 DN, so the medians land on 527.417 / 527.500 / 527.583: the R/G/B differences are one quantization step. ±0.0008 DN (1.2533 s/√n) treats ~3 M pixels as independent and ignores quantization and frame-common offset. Image effect negligible (~3 × 10⁻⁵ of full scale); the stated ± breaks results2.json's "no invented uncertainties" **Fixed:** black = mean of non-defective per-pixel means; SE = sd(frame means)/√N. Rerun `--data full --calibrate` to replace `calibration/dark_frames.csv`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Mean over non-defective pixels; SE = sd(frame means) / √N                                                                                                                                                                                                   | `calibration.dark_frame_statistics`, `black_and_read_noise`                                                                            |
| ⬜     | [opt] | R6  | **Shading map misregistered at the right and bottom edges.** 251 blocks cover 2008 of 2015 columns (188 → 1504 of 1511 rows), but `cv2.resize` stretches them over the full width: up to ~7 plane px off where the falloff is steepest. Held flat beyond the outermost block centers, plus reflect-border blur: ~1–2% under-correction at the extreme edges                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Resize to (ww·8, hh·8), then edge-pad the remainder. Cross-check: a DNG `OpcodeList` GainMap (`exiftool -OpcodeList*`) would be the manufacturer's shading map (also answers Q19)                                                                           | `calibration.expand_shading`                                                                                                           |
| ⬜     | [opt] | R7  | **WB saturation cap clips real colors**, not just blown highlights: a raw red of 0.4 × 2.71 = 1.08 is clipped though raw was fine. Shifts bright saturated hues (apple, fungus). Ablation costs unaffected (truth and test capped alike)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Cap only in 2×2 tiles where some raw plane reached 1                                                                                                                                                                                                        | `isp.saturation_cap`, `white_balance_planes`                                                                                           |
| ⬜     | [opt] | R8  | NLM's h is not literally "in noise sd": OpenCV weights exp(−d² / (h²·C)) with d the patch-mean L1 distance. Two pure-noise patches (unit sd, 4 channels) give d ≈ 4.5, so w ≈ 0.28 at h = 2 and 0.006 at h = 1, which is why h = 1 barely filtered. The synthetic tuning stands                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Reword the docstring                                                                                                                                                                                                                                        | `isp.nlm_denoise_planes`                                                                                                               |
| ⬜     | [opt] | R9  | CCM does not preserve white: row sums map balanced neutral to (0.952, 1, 0.800) vs. D50 (0.964, 1, 0.825), a faint green tint                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | White-preserving constrained fit, or note it in the report                                                                                                                                                                                                  | P1 `color_measurement`                                                                                                                 |
| ⬜     | [opt] | R10 | "Tone curve" is the sRGB transfer function after a hard clip at the 99.5th percentile                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Call it that in the report, or add a shoulder                                                                                                                                                                                                               | `isp.tone_curve`                                                                                                                       |
| ✅ | [opt] | R11 | `full_frame_demo` does not clamp b < 0 the way Part A does. **Fixed:** `scene_calibration` (used by `full_frame_demo` and Part C) clamps b at 0. | Same `max(b, 0)` | `project2.full_frame_demo` |
| ⬜     | [opt] | R12 | Console says "sd", LaTeX says "standard error"; the code computes the SE over tiles (scene-content dependence, not measurement error)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | One wording everywhere                                                                                                                                                                                                                                      | `project2.py` table notes                                                                                                              |
| ⬜     | [opt] | R13 | **Frame 0 is 1.2–1.3% brighter than the other frames** of the ISO 2000 sample (outdoor light drift), found while writing R1. Now divided out before every noise fit. The Part A ablation still compares frame 0 against the leave-one-out truth unmatched, so every row, baseline included, carries the same brightness error; costs are paired, so they mostly cancel                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Decide whether to match frame 0's brightness to the truth before the ablation (defensible: the drift is the light, not the pipeline) and say which in the report                                                                                            | `noise_iso.frame_gains`                                                                                                                |
| ✅     | [req] | R14 | **Read noise unresolved at most ISOs.** The free fit's intercept b is the variance at zero signal, extrapolated from bins that start well above black; on a lit scene b is ~1% of the darkest bin's variance (a·x = b only 5 DN above black), so b swung negative at ISO 80, 200 and 2000 and read noise came out NaN, including in results2.json. **Fixed, one recipe at every ISO:** dark frames now at all five burst ISOs; b = (rms read noise of the four channels / span)² from the dark frames at the burst's own ISO (no nearest-ISO substitute), and only a is fitted, through (0, b) (`b_fixed`). Read noise in e⁻ = read [DN] / K with both errors. The read noise now has an SE from the frame-to-frame spread of each frame's share of the temporal variance. Cross-check printed by `--calibrate`: ISO 200 dark frames vs. the photon-transfer intercept √c (2.26 DN). Sample: K 2.47 → 2.29 DN/e⁻ (a free negative b had steepened the slope). **Your turn:** `--data full --calibrate --noise-iso --part-a --part-b --retrain`                                                                                                                                                                                                                                                                                          | `noise_iso` diagnostics (block means) still fit b freely: they test the slope, not the floor                                                                                                                                                                | `calibration.read_noise_floor`; `burst.noise_model_from_burst(b_fixed=)`; `project2.noise_fit`                                         |
| ✅ | [opt] | R15 | **Noise2Noise in the stabilized domain: the docstring's bias claim was wrong.** The transform f is concave, so a noisy target's stabilized mean sits below f(clean) (Jensen). To second order the network's target is offset by −(ρa/4)(ax + c)^(−1/2) in stabilized units, which the inverse turns into **−ρa/4 in linear units at every signal level** (ρ ≤ 1: target noise variance over a raw frame's). It does not shrink with counts, and the 3a²/8 term plays no part. It is small because a is small: at most 1.6 × 10⁻⁴ of full scale (0.6 DN) at ISO 2000, 0.15 DN at ISO 64. **Fixed:** docstring rewritten with the derivation; `lrn.n2n_target_bias`; test against simulation. No code path changes, no numbers move | Report: one sentence, negligible next to the scores' uncertainty | `learned.n2n_pairs`, `n2n_target_bias`, `tests/test_learned.py` |
| ✅ | [opt] | R16 | **Part C mean confidence: estimator and reading.** The point estimate was pooled over detections while its standard error came from per-scene means, so the two described different estimators (busy scenes weighed more in the mean than the SE assumed). And only detections above 0.5 are averaged, a conditional mean: a version that finds only easy objects scores high, which is why raw minimal led the table (0.868 on 55 detections) without serving the detector better. **Fixed:** mean of per-scene means with its SE over scenes (scenes without detections drop out, count recorded as `confidence_scenes`); console and LaTeX caption say it is conditional and does not rank the versions | **Your turn:** rerun Part C (`--recompute` not needed: the summary is recomputed from the cached detections) | `detector.confidence_mean_se`, `project2.detector_summary` |
| ✅ | [req] | R17 | **A bilinear-resampled truth favors smooth outputs; Noise2Noise learns that blur.** Bilinear shifts blur the scene, not only the noise. The Part B truth is the mean of bilinear-aligned frames, then bilinear-shifted onto frame k; the N2N target goes through the same two steps, so N2N learns to match the truth's blur. Sample burst (ISO 2000, frames 1–4), raw PSNR, truth rebuilt with an exact Fourier shift (reflect-padded): N2N − DnCNN +0.59 → **−1.07 dB**; DnCNN − NLM +0.11 → **−1.05 dB**. The Fourier truth is the right one: the noisy frame scores 41.73 dB against it and the noise model predicts 41.83; against the bilinear truth it scores 40.76 (1 dB of scene-blur error). High-pass energy relative to the Fourier truth: bilinear truth 0.84, N2N 0.71, DnCNN 0.89. Fits the full data: N2N's lead is largest at ISO 64 and 80, where noise is smallest next to scene detail. Also corrects the R1 note that moving the truth "lowers every method's score alike". Part A's truth (mean of bilinear-aligned frames) likely carries the same bias, most visibly in the sharpening cost | Build truths and N2N targets with an all-pass Fourier shift (as `burst.cosite_reference`), rerun Part B and Part A; display-domain shifts will differ from the raw numbers above. **Fixed in code:** `burst.fourier_shift_image` (reflect-padded phase ramp) behind `undo_shift(..., burst.FOURIER)`; `--align fourier` (default) aligns every burst and moves every truth and N2N target with it in Parts 0, A, B and `--noise-iso`; `--align bilinear` reproduces the old construction. Burst-average caches and the N2N model record the method and rebuild / retrain when it differs. 4 more px are cut after alignment (edge ringing). **Sample, display PSNR (ISO 2000):** DnCNN − NLM +1.29 → **+0.50 ± 0.06 dB**; DnCNN raw PSNR now 0.9 dB *below* the noisy frame (it smooths real texture: high-pass energy 0.88–0.90 of the truth's, was read as 1.12 against the blurred truth). Part A: removing sharpening went from +1.10 dB better to **−0.05 ± 0.05 (neutral)**; sharpen-first cost +0.69 → +0.51; truth ceiling 40.70 → 40.05 dB (its noise is no longer smoothed). Part 0 unchanged (reference and test both come from the same mean). The sample N2N trains on the test scene, so it can't judge N2N. **Your turn:** `--data full --part0 --part-a --part-b --n2n` (caches rebuild and N2N retrains on their own; the supervised DnCNN trains on binned single raws and needn't retrain) **Full rerun (Dec 5):** DnCNN − NLM +0.89 to +1.22 dB (was +1.52 to +1.87); N2N − DnCNN **+0.68 ± 0.04 (ISO 64) to +0.90 ± 0.04 dB (ISO 2000), now growing with ISO** (was +0.71 to +3.00, largest at ISO 64 and 80). Part A: removing sharpening still *raises* PSNR on the full frame (−0.96 ± 0.04 dB cost; the sample's −0.05 was the grass-only crop); sharpen first +0.63 ± 0.03; truth ceiling 37.99 ± 0.23 dB. Part 0: MHC − bilinear −0.08 / +1.03 (co-sited) / +1.32 (box) dB, unchanged | `burst.aligned_frames`, `shift_to_frame`; `learned.n2n_pairs`, `burst_pairs` |

### Part 0: demosaicing rescored on the averaged burst (Q10)

| Status | Label | Task                                                                                                                                                                                                                                                                                                          | Reuse                                                                                                                    |
| :----- | :---- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------- |
| ✅     | [req] | Four [[Bayer CFA]] planes loaded per frame, aligned on G1 by [[Phase correlation]], averaged in one pass                                                                                                                                                                                                      | `burst.load_rggb_planes`, `average_burst_planes` (new) over HW7's `estimate_shift`, `undo_shift`                         |
| ✅     | [req] | 2×2 [[Ground truth]] (R, (G1+G2)/2, B) from the average, re-mosaicked, scored with [[Bilinear demosaicing\|bilinear]] and [[Malvar-He-Cutler demosaicing\|MHC]]: [[PSNR]] and [[SSIM]] ± uncertainty                                                                                                          | `burst.planes_to_rgb` (= HW4 `quarter_rgb`, tested), HW5 `dm.*`                                                          |
| ✅     | [req] | Residual noise left in the reference, from an even/odd half split                                                                                                                                                                                                                                             | `burst.half_split_sigma` (new), tested against σ/√N                                                                      |
| ✅     | [opt] | Same scores against a single-frame reference, to show the ranking flip, and the predicted noise share of each MSE                                                                                                                                                                                             | HW5 `dm.expected_noise_mse`                                                                                              |
| ✅     | [opt] | Cache the burst average (`.npz`) so Part A and reruns skip the 20+ raw reads                                                                                                                                                                                                                                  | `project2.burst_average`                                                                                                 |
| ✅     | [req] | **Run on the real burst**: `set3_ISO2000`, 20 frames. Averaged-reference noise 3.5 DN, noise share of MSE 1%, so ISO 2000 is quiet enough and stays the reference (Q12)                                                                                                                                       | `uv run python project2.py --part0`; log in `misc/project2_output.txt`                                                   |
| ⬜     | [opt] | Cross-check on the base-ISO burst: does MHC − bilinear stay near 0 dB?                                                                                                                                                                                                                                        | One command: `--demosaic-burst images/iPhone16/Lightroom/Project2/Still-Life/stable/set5_ISO64`                          |
| ⬜     | [opt] | Alignment on the drifting `unstable/` burst: shifts > 1 px, phase-correlation peaks, half-split check                                                                                                                                                                                                         | Same Part 0 code: `--data full --demosaic-burst images/iPhone16/Lightroom/Project2/Still-Life/unstable`                  |
| ✅ | [req] | Explain why MHC doesn't beat bilinear even against the clean reference (−0.08 ± 0.05 dB). Start with R3 (2×2 reference not co-sited; rescore on a box-downsampled reference), then per-tile MHC − bilinear and the apple, fungus and grass. A candidate for the assignment's "stage whose cost surprises you" **Explained (R3):** the 2×2 reference's R and B are not co-sited; co-siting them flips the full-frame difference to +1.02 ± 0.05 dB. | `metrics.psnr_with_uncertainty(...)["tile_mse"]`; HW5 `dm.find_mhc_worse` (item 18) |
| ✅     | [opt] | Decide whether to commit a cached burst average for graders (was a TODO in `project2.burst_average`)                                                                                                                                                                                                          | Not committed: Prof. McNames' notes ask for the 512 × 512 sample instead, and `output/` is already on Google Drive (Q14) |
| 🟡     | [req] | Report paragraph + crop figure (`part0_crop_busiest.png`). README paragraph, table and Figure 1 done (Dec 6); the report itself pending                                                                                                                                                                                                                                                     | HW5 `crop_figures.plot_crop_comparison`                                                                                  |

### Part A: classical pipeline

| Status | Label | Task                                                                                                                                                                                                                                                                                                                                                                                                             | Reuse                                                                                               |
| :----- | :---- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------- |
| ✅     | [req] | [[Black level]] subtraction + saturation: per channel from the new dark frames; values above saturation capped at 1; negatives kept for the denoiser; after white balance a position-dependent cap so clipped highlights stay neutral                                                                                                                                                                            | `isp.subtract_black`, `isp.saturation_cap`; `calibration.black_and_read_noise`                      |
| ✅     | [req] | [[Defective pixel correction]]: a pixel is hot only if its dark mean is 6 robust sd above its channel (statistical) AND 5 × the single-frame read noise (visible in one photograph); the image's nearest-ISO list plus flat-field dead/bright pixels; median of the 8 same-color neighbors. Real data: about 108 hot at ISO 2000, 0 at ISO 64, 0 dead/bright; thousands of "warm" pixels recorded, not corrected | `calibration.hot_pixels`, `local_defects`, `isp.correct_defects`                                    |
| 🟡     | [req] | [[Lens shading]] **per Bayer channel**: calibrated from 8 well-exposed flats (ISO 200). Corner/center 0.21 in every channel: check against Project 1's shading before trusting it (Q19). Edge misregistration of the upsampled map: R6                                                                                                                                                                           | `calibration.shading_maps`; `calibration/shading_rggb.*`; `partA_shading_maps.png`                  |
| ✅     | [req] | [[White balance]] before demosaic + the why: MHC's cross-channel gradient correction assumes a neutral edge steps equally in every channel, which is only true after balancing. Measured: same error both orders for bilinear (exact), 0.63× the error for balance-first MHC                                                                                                                                     | `isp.white_balance_planes` docstring; `test_wb_order_does_not_matter_for_bilinear_but_does_for_mhc` |
| ✅     | [req] | Bilinear demosaic, from scratch, tested                                                                                                                                                                                                                                                                                                                                                                          | `demosaic.bilinear_demosaic`, `tests/test_demosaic.py`                                              |
| ✅     | [req] | MHC demosaic, from scratch, tested                                                                                                                                                                                                                                                                                                                                                                               | `demosaic.mhc_demosaic`                                                                             |
| ✅     | [req] | Edge-aware classical denoiser: [[Non-local means]] on the four Bayer planes after a [[Variance-stabilizing transform]] built from the measured noise model, gains tracked                                                                                                                                                                                                                                        | `isp.nlm_denoise_planes`; strength from a synthetic sweep (Decisions)                               |
| ✅     | [req] | [[Color correction matrix]] from P1: mean of the 7 cloudy per-chart matrices (XYZ, D50), then Bradford to D65 and XYZ → linear sRGB, folded into one 3×3                                                                                                                                                                                                                                                         | `calibration.color_matrix`, `camera_to_srgb` (tested against colour-science)                        |
| ✅     | [req] | [[Tone curve]]: one exposure scale (99.5th-percentile luminance → 0.9), then sRGB                                                                                                                                                                                                                                                                                                                                | `isp.exposure_for`, `isp.tone_curve` (`psu.linear_to_srgb`)                                         |
| ✅     | [req] | [[Unsharp masking]] on the display image (σ 1 px, amount 0.6 as in `psu.preference_tune`)                                                                                                                                                                                                                                                                                                                        | `isp.unsharp`                                                                                       |
| ✅     | [req] | Ablation table on the full frame: your three changes + skip black level, bilinear, and each stage removed; cost ± paired uncertainty and a clean-input column (rerun after this patch: defects are now per ISO). Clean column fixed (R2) and truth residual noise reported (R4); full rerun Dec 5 (Talking points)                                                                                                    | `project2.run_part_a`; `partA_ablation.csv/.txt`, `partA_ablation_crops.png`                        |
| ✅     | [req] | Tests: stage idempotence (defect correction), defect map on synthetic hot pixels, constant image through both demosaicers, analytic display value of a gray, analytic pedestal when black level comes late                                                                                                                                                                                                       | `tests/test_isp.py`, `tests/test_calibration.py`                                                    |
| ✅ | [req] | Photon transfer curve with the current Lightroom profile, from the flat-field pairs (16 pairs, ISO 200 after removing the unpaired file): K = 0.7897 ± 0.0032 DN/e⁻, read noise 2.87 ± 0.02 e⁻ (P1 at ISO 64: 0.2532 DN/e⁻, 7.24 e⁻) | `calibration.photon_transfer` → P1 `noise_measurement.measure_ptc` |
| ⬜     | [opt] | If NLM's strength is to be tuned on real data, tune it on a different burst (e.g. `set2_ISO1000`), never on the scored one                                                                                                                                                                                                                                                                                       | `--demosaic-burst`; `isp.NLM_H`                                                                     |
| ⬜     | [opt] | Compare against OpenCV's demosaic as a known-good reference                                                                                                                                                                                                                                                                                                                                                      | `make_figures_07.opencv_demosaic`                                                                   |
| ⬜     | [opt] | [[Guided filter]] or [[Bilateral filter]] as a second classical denoiser                                                                                                                                                                                                                                                                                                                                         | `cv2.ximgproc.guidedFilter`                                                                         |

### Part B: learned denoiser

| Status | Label | Task                                                                                                                                                                                                                                                                                                                                                                                          | Reuse                                                                                    |
| :----- | :---- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------- |
| ✅     | [req] | Small [[DnCNN]]: the HW7 `SmallDnCNN` (6 × 3×3 convs, 32 maps, residual), widened to 4 input/output channels (the R, G1, G2, B planes together, like the NLM); 39,332 parameters (was written as 21,860; `results2.json` has the count)                                                                                                                                                                                                              | `denoiser.SmallDnCNN(c_io=4)` (HW7 default unchanged, tested)                            |
| ✅     | [req] | Training loop: HW7's Adam/MSE loop with a new `sampler` hook that draws fresh synthetic noise for every batch                                                                                                                                                                                                                                                                                 | `denoiser.train_denoiser(sampler=...)`, `learned.train`                                  |
| ✅ | [req] | Noise model per burst ISO, var = a·x + b, from frame 0 (brightness-matched, never resampled) against the mean of the other frames (no spatial assumption). ISO 2000 (sample): b fixed from the dark frames at the same ISO, a fitted (R14): K = 2.29 ± 0.04 DN/e⁻, read noise 3.62 DN = 1.58 ± 0.03 e⁻ (free fit: 2.47 with b < 0). **Full (Dec 5):** K = 0.634, 0.673, 1.088, 2.093, 2.341 DN/e⁻ at ISO 64, 80, 200, 1000, 2000; read noise 2.91, 2.88, 2.24, 1.72, 1.55 e⁻ | `burst.noise_model_from_burst`; run Part A with `--demosaic-burst` on the other ISO sets |
| ✅ | [req] | Synthetic pairs: clean = the 19 detector-folder raw frames at ISO ≤ 200 (never the still life), black level and defects removed, binned 2 × 2 within each plane (their own noise ÷ 4); noise = a·Poisson(x/a) + N(0, b) per patch at ISO 200, 1000, 2000 using each burst's fitted (a, b); 3000 steps × 16 = 48,000 pairs. Trained on the full data | `learned.make_sampler`, `clean_planes_from_raw`, `project2.clean_training_images` |
| ✅ | [req] | Evaluate on **real** held-out pairs: frames 0–3 of every burst, each against the aligned mean of the burst's other frames (brightness-matched); raw PSNR, display PSNR, SSIM, [[LPIPS]] (per tile) for noisy / NLM / DnCNN at each ISO, DnCNN − NLM paired. Sample: **+0.79 ± 0.10 dB** at ISO 2000. **Full (Dec 5):** DnCNN − NLM +1.22, +1.11, +0.97, +0.94, +0.89 dB at ISO 64 → 2000 (± 0.04–0.06); better SSIM and LPIPS at every ISO. In raw PSNR the DnCNN sits 0.3–0.5 dB *below* the noisy frame at ISO 200 and above, while N2N gains 0.6–0.9 dB over it (untested; check written up in the README's "What I would do next" and the ⏸ row below) | `project2.run_part_b`, `partB_summary.csv`, `partB_denoise.txt` |
| ✅     | [req] | Residual noise of the reference: even/odd half split of the frames other than the scored one, in DN; reported as [std, the absolute difference between the std and MAD estimates]                                                                                                                                                                                                             | `learned.reference_residual_noise` → `denoise_reference_residual_noise_dn`               |
| ✅ | [req] | Failure crops: where the DnCNN loses most and wins most against NLM, with an automatic verdict from the high-pass energy and the correlation with the truth's detail (fabricated / erased / faithful). Sample: faithful in both. **Full:** faithful in all 20 scored frames; loses crop 0.88 of the truth's high-pass energy (correlation 0.92), wins crop 0.87 (0.88) | `learned.detail_verdict`, `worst_window`; `partB_crop_dncnn_loses.png`, `_wins.png` |
| ✅ | [req] | Diagnose any loss to NLM honestly: there is none. The DnCNN beats NLM at every ISO (+0.89 to +1.22 dB after the R17 rerun, largest at ISO 64 and 80 outside its training range). The white-vs-correlated-noise question is answered instead by Noise2Noise beating the DnCNN (README "What I would do next") | After the full run |
| ⏸ | [opt] | If the DnCNN underperforms on real data: synthesize correlated noise matching the measured neighbor correlation (R1) and retrain Future work in the README. | `noise_iso.noise_whiteness` gives ρ |
| ⏸ | [opt] | **Raw-PSNR unknown: error by brightness bin.** At ISO 200, 1000, 2000 the supervised DnCNN scores 0.27, 0.49, 0.45 dB *below* the noisy frame in raw PSNR but ~1.2 dB above it in display PSNR; N2N is above on both. Hypothesis: it wins in the shadows (which the tone curve stretches) and adds a small error in the bright regions, which dominate linear MSE because shot noise grows with signal. Check: 8–10 bins by truth brightness, MSE (and mean error, to separate bias from lost texture) per bin for noisy / NLM / DnCNN / N2N, Part B's frame-and-tile uncertainty. Written up as future work in the README (\"What I would do next\"); not implemented (Dec 6 decision) | Part B's saved outputs; `project2.summarize_pairs`; no training |

### Part C: deployment and the detector

| Status | Label | Task                                                                                                                                                                                                                                                                                                          | Reuse                                                                                                                               |
| :----- | :---- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------- |
| ✅     | [req] | [[ONNX]] export with free H, W; matches PyTorch                                                                                                                                                                                                                                                               | `onnx_export.export_denoiser`, `compare_with_pytorch`, `tests/test_onnx_export.py`                                                  |
| ✅ | [req] | Learned-stage latency at a stated size: the Part B DnCNN exported to ONNX (4 planes in, free H and W), timed on one full frame's planes (2015 × 1511 per plane = a 4030 × 3022 frame), mean ± sd, first run discarded. Sample (2-core Xeon): 2.5 s **Full (Apple M1, 8 cores):** onnxruntime CPU 1145 ± 154 ms; **latest run (README):** 1117 ± 27 ms. | `ox.export_denoiser` (HW7, now C channels), `time_session`; `project2.learned_stage_latency`; `partC_learned_latency.csv` |
| ✅ | [req] | GPU latency on your Mac: the same network in PyTorch on MPS, synchronized (`ox.time_torch`); onnxruntime has no Apple-GPU provider, so its CoreML provider is also timed when available **Full:** PyTorch MPS 192 ± 5 ms; onnxruntime CoreML 547 ± 155 ms; **latest run (README):** MPS 191 ± 3, CoreML 351 ± 5 ms. | `ox.time_torch`, `gpu_name` |
| ✅ | [req] | End-to-end time per stage on every detector scene (full 12 MP frames), mean ± sd over frames; slowest stage and its share. Sample: 8.6 s, denoise 50% (CPU DnCNN), demosaic 32%. Gap vs. phone: talking point **Full:** 2.71 ± 0.22 s per 12 MP frame (19 scenes); demosaic 49%, tone curve 24%, DnCNN on MPS 13%. | `project2.detector_versions`, `partC_scenes.csv` |
| ✅ | [req] | Pretrained detector (Faster R-CNN ResNet-50 FPN v2, COCO) at 0.5 on phone JPEG, my ISP and raw minimal, all oriented to the JPEG and shrunk to 1344 px; detections, mean confidence (se by scene), agreement with the phone (2 × matches / both counts; same class, IoU > 0.5) and hand-labeled classes found ~~⚠️ Redo after the crop fix~~ **Full, 19 scenes (Dec 5, after the crop fix):** detections phone / mine / raw minimal 99 / 79 / 46; agreement with the phone 0.723 ± 0.058 (mine), 0.468 ± 0.087 (raw minimal); labels found 0.76 / 0.74 / 0.52 | `my_library/detector.py`, `project2.run_part_c`; `partC_detector.txt`, `partC_detections.png` (+ `_2.png`, `_3.png`, …: every scene, 3 per page, phone / mine / raw minimal, every box) |
| ✅ | [req] | Detector scene table: which scenes, lighting (sets the WB), COCO objects, what makes each hard. 20 scenes marked `use = y`. | `make_sample_data.py --tables-only` writes `misc/detector_scenes.csv` pre-filled from the files; hand columns survive re-runs (Q15) |
| ⬜     | [opt] | Check the street lighting type on the block of `APC_0872` (halogen headlights in frame; which P1 round is closest?)                                                                                                                                                                                           | Your note in `misc/detector_scenes.csv`                                                                                             |
| ✅ | [opt] | Ask your SIL what lighting is in her living room and kitchen (probably LED and fluorescent); relabel `APC_0885` and any other scenes shot there. ANSWER: SIL said they were LED. `APC_0885` is labeled `led`. | Your note in `misc/detector_scenes.csv` |
| ✅ | [req] | **Fix the JPEG crop matching (bug found Dec 3).** The phone JPEGs are 16:9 center crops (full width) of the 4:3 raw frame. `find_rotation` rejects every turn on aspect ratio, returns k = 0 with correlation −inf, and `to_reference_frame` squashes my 4:3 versions into 16:9. Checked on `APC_0689`: the JPEG matches the center 16:9 band of my output at correlation 0.99, offset 126 px of 1008. Fix: for each turn, find the JPEG's crop in my image (template matching), crop instead of resizing, then rerun Part C (`--recompute`) **Fixed in code (Dec 4):** `det.find_alignment` searches turn, width ratio and offset (coarse, then to the pixel at full size) and `to_reference_frame` crops; on `APC_0689` it finds the centered crop (y0 = 126, correlation 0.986). Older cached scenes are recomputed automatically (the alignment method is recorded per scene). ✅ Rerun Dec 5 | `det.find_alignment`, `to_reference_frame`, `resized_turn` |
| ✅ | [req] | Which display stages help / are neutral / hurt: my ISP minus my ISP without sharpening, the tone curve, the color matrix or denoising, paired over scenes, against both references (> 2 se = helps / hurts) **Full (Dec 5): all four neutral** (agreement with − without: sharpening −0.003 ± 0.006, tone curve +0.055 ± 0.060, color matrix −0.049 ± 0.044, denoising +0.039 ± 0.038) | `project2.detector_summary`, `partC_stage_effects.csv` |
| ⬜     | [opt] | Gradio front end for the demo                                                                                                                                                                                                                                                                                 | `gradio` is in the learning group                                                                                                   |

### Ambition (pick one; see Q9 answer)

| Status | Label | Task                                                                                                                                                                                                                                                      | Reuse                                                                          |
| :----- | :---- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------- |
| ✅     | [amb] | [[Noise2Noise]] from two **real** burst frames vs. supervised: full data, windows disjoint from the test crop; N2N ahead at every ISO: **+0.68 ± 0.04 dB (ISO 64) to +0.90 ± 0.04 dB (ISO 2000)** after the R17 Fourier-alignment rerun (Dec 5); the first run's +0.71 to +3.00 dB was against a bilinear-blurred truth that N2N's target shared. LPIPS ties the DnCNN at ISO 64 and 80. Two follow-up checks written up as future work in the README ("What I would do next"), not run | `learned.n2n_pairs`, `pair_gains`; `project2.train_n2n`; `models/dncnn_n2n.pt` |
| ⬜     | [amb] | [[INT8 quantization]] of the ONNX model: ΔPSNR and Δlatency                                                                                                                                                                                               | `onnxruntime.quantization.quantize_static`                                     |
| ⬜     | [amb] | [[Joint demosaic and denoise]] network vs. separate stages                                                                                                                                                                                                | `SmallDnCNN` with 4-ch packed Bayer in, 3-ch out                               |
| ⬜     | [amb] | [[Ultra-wide camera]] through the same pipeline                                                                                                                                                                                                           | P1 ultra-wide geometry run                                                     |
| ⬜     | [amb] | [[Local tone mapping]], argued not measured                                                                                                                                                                                                               | —                                                                              |

---

## Deliverables

| Status | Item                                                                                                                                                                         |
| :----- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 🟡     | Public GitHub repo: README, results table, one-command reproduction, tests, history. All in place on `feature/project2`; left: merge, make the repo public, ✏️ cells                                                                                          |
| ✅ | `results2.json` following `misc/results2.template.json`: 60 of 60 entries, valid. Part C's detector entries refreshed by the Dec 5 rerun after the crop fix |
| 🟡 | `sample_data/` ✅, ONNX model ✅, repository < 100 MB ✅; README capture description drafted (✏️ cells left); still to do: committed figures (Prof. McNames' data notes) |
| ⬜     | Report, 3–5 pp: ablation table, classical vs. learned, latency, detector results, ≥ 3 crops; every number states its reference and uncertainty                               |
| 🟡     | Decisions-and-verification statement, 1 p: decided/rejected, AI tools and uses, how checked, still unsure. Draft from the "Decisions and verification" section               |
| ⬜     | Demo video, 2–4 min: pipeline running on a raw file, before/after of one stage, one thing not in the report                                                                  |
| ⬜     | Resume line, written by me                                                                                                                                                   |
| ⬜     | Single PDF (report + statement + resume line), repo URL and video link on page 1                                                                                             |

---

## Open questions (answer inline)

1. **P1 calibration on disk.** _Answer:_ See `./project1_output.txt`.
   _Follow-up:_ that log stops at the `color` heading, so the WB gains and CCM aren't in it. Can
   you paste the rest of the color section (it prints the pooled matrix), or should `project2.py`
   rerun P1's `measure_color` on the ColorChecker images once and cache the result?
   _Answer:_ Python crashed during that run and I forgot to rerun it. The color results are now
   in `./project1_output.txt`.
   _Reply:_ Thanks. The log has the ΔE tables but prints neither the matrix nor the gains.
   P1's color step does save the pooled CCM for every illuminant round to
   `output/project1/color/color_matrices.json`. Please copy that file into this repo as
   `misc/project1_color_matrices.json` so Part A can load it. The WB gains aren't saved
   anywhere; Part A will recompute them with HW4's `gains_from_gray` from the chart round that
   matches the scene light (Q13). _Answer:_ I'm rerunning `hw4.py` and saving that output into
   `misc/` as well; I don't remember if it prints the white balance gains or not.
   _Reply:_ It does: deliverable 05a in `misc/hw4_output.txt` lists gR, gG, gB per chart. Over
   the 7 cloudy charts: R 2.706 ± 0.016, B 1.481 ± 0.012 (sd), G 1. With
   `misc/color_matrices.json`, P1's color calibration is complete for Part A. ✅
2. **Bursts.** _Answer:_ Sets of 20–25 photos of the same still-life scene at ISO 200, 1000, 2000
   (used for HW7 because it had the most noise), 80 and 64. A close-up of an autumn lawn with pine
   cones, pine needles, large flat leaves, bright orange fungus and a bright red apple. ✅
3. **Capture 3.** _Answer:_ Yes, Lightroom saves DNG + JPEG from one press. ✅
4. **Noise model at high ISO.** _Answer (counter-question):_ Would it be faster to run HW7 over the
   ISO 64 burst set and use the dark frames from Project 1, despite the slightly more aggressive
   Lightroom "raw" processing? Or should I retake the dark frames under this new less aggressive
   processing at either ISO 64 or ISO 2000?
   _Reply:_ Neither is needed for the noise model. The bursts themselves give it, at exactly the ISOs
   and processing settings that Part B tests on. `dm.estimate_noise_model` (HW5 item 15b) fits
   var = a·s + b from **one** frame by comparing each G1 site with its four diagonal G2
   neighbors, which cancels the scene. In DN, K = a·(saturation − black), and the read noise is
   √b·(saturation − black)/K electrons. Run it on one frame per ISO. Check the ISO 64 result
   against P1's photon transfer fit, which gave K 0.2532 DN/e⁻ and 7.24 e⁻. If the two agree,
   the method is validated. If they differ, the gap measures the change in Lightroom processing,
   and that's a report sentence. One caveat: the fit assumes independent pixels, and correlated
   noise biases it, so the ISO 64 check matters. ==**Do retake dark frames**, but only for the hot-pixel
   map: ~10 lens-capped frames at ISO 2000 with the current settings. Hot pixels scale with
   gain, so high ISO shows them best. Add ISO 64 if it costs nothing.==
5. **Detector.** torchvision Faster R-CNN (more accurate, slower) or SSDlite (fast)? Fixed threshold
   0.5? _Answer:_
   _Reply (Dec 3, decided so Part C could be built tonight; change if you disagree):_ Faster R-CNN
   ResNet-50 FPN v2 (torchvision's most accurate COCO model in the box, and it runs on MPS), fixed
   threshold 0.5. `--det-threshold` and `--det-iou` change them.
6. **Detail scene.** _Answer:_ The scene has a red apple; green leaves of grass, dandelion and pine
   needles; and some orange fungus. ✅ (the ISO 64 still life is the detail scene)
7. **`results2.template.json`.** _Answer:_ Added (`misc/`). ✅ `my_library/results.py` validates against it.
8. **GPU.** _Answer:_ CPU for now; Orca not set up yet. ✅
9. **Ambition item.** _Answer (counter-question):_ What is remaining for the Noise2Noise ambition
   item? Would implementing INT8 quantization speed up running on ONNX?
   _Reply:_ For **Noise2Noise**, HW7 Problem 8 trained on two _synthetic_ Gaussian copies of the burst
   average. The ambition item asks for two _real_ frames of the burst. Here's what's left:
   (a) pair frame _i_ with frame _j_ of one burst as input/target; `train_denoiser` already takes
   any two arrays. Shift by whole pixels only, so the target's noise stays independent of the
   input's and unfiltered (`undo_shift` warns that a fractional shift smooths noise).
   (b) Score it with the Part B evaluation next to the supervised model (target = burst average)
   and NLM. Most of the code exists: about one function plus a training run. There's a physics
   point to make too: the expected N2N/supervised loss gap is σ², and HW7 Problem 9 already
   measured it.
   For **INT8**: possibly, but it isn't guaranteed. Dynamic quantization mainly targets matrix
   multiplies and often does nothing for, or even slows, a conv-only net like this one. _Static_
   quantization (QDQ, calibrated on a few crops) can speed up convs by roughly 1.5–3× on CPUs with
   int8 dot-product instructions. A 6-layer, 32-channel net may be memory-bound and gain less. The
   PSNR cost is usually a few tenths of a dB or less. Either outcome is a reportable result.
   Recommendation: do Noise2Noise first, because it reuses more code and has more to say.
   Add INT8 if an hour is left. _Answer:_ Let's target doing the Noise2Noise part, but only after
   required parts are complete, unless it would aid in or potentially modify the results of a required
   part, then let's tackle it just before that part. ✅
10. **Week 1 rescore.** _Answer:_ Let's do this as a "Part 0" of Project 2. ✅ Code done; see Part 0
    table.
11. **Detector scenes.** Have the 10–20 capture-3 scenes (raw + JPEG, some dim/backlit/high ISO) been
    shot? If not, they are now the longest pole for Part C. _Answer:_ I have 34+ images in the Lightroom
    app that I took for this purpose. They still need to be transfered to the computer. I used different
    ISO and shutter speed settings to take pictures of everyday objects and I'm hoping I won't have to
    take more. ✅ Enough: the assignment asks for 10–20. Next step is the transfer (photo-shoot row 3).
12. **Part 0 burst.** `DEMOSAIC_BURST_DIR` defaults to `set3_ISO2000`, as you suggested. I'd lean
    toward ISO 64: the assignment wants the noise "far enough below the interpolation
    error", and the ISO 64 still life is also the base-ISO detail scene. The run prints a "noise
    share of MSE" column that settles it. What are the folder names of the other ISO sets?
    _Answer:_
    ```
    tree -d -L 2 images/iPhone16/Lightroom/Project2/
    images/iPhone16/Lightroom/Project2/
    ├── Dark_Frames
    │   ├── ISO2000
    │   └── ISO64
    ├── Detector_Scenes
    └── Still-Life
        ├── stable
        └── unstable
    ```
    _Reply:_ The ISO 2000 run settled it: the averaged reference's noise is 3.5 DN, 1% of each
    method's MSE, so ISO 2000 stays the reference. An optional ISO 64 cross-check is in the Part 0
    table. ✅
13. **Scene lighting.** Under what light were the still life and the detector scenes shot
    (overcast, shade, sun, indoor LED)? P1 has a CCM for each of florescent, led, incandesent,
    cloudy1, cloudy2 and shade. Part A will use the closest round's CCM and gains, e.g. cloudy for
    an overcast lawn. _Answer:_ The still-life shots were all taken outdoors under cloudy skies.
    The detector scenes were taken under a variety of lighting conditions and I intentionally
    varied the on-camera white balance (though hopefully the raw processing settings don't apply
    any white balance; I remember setting that option to 0 in the processing profile) because
    I thought the assignment wanted tricky photos for the detector. Thankfully, I have about
    35 photos so I am hoping around 20 of them are useful. I can individually label the lighting
    conditions each of the detector scene images were taken under if that would be helpful.
    _Reply:_ For the still life, use the cloudy gains and CCM (see the Part A rows). On the
    detector scenes: the on-camera WB setting doesn't change the raw values in a DNG. It is only
    stored as metadata (`AsShotNeutral`), so the raw path is unaffected; check one file to be
    sure. Since those scenes span several lights, a single P1 round would be wrong for most of
    them. Labeling would help; see Q15. ✅
14. **Cached burst average in the repo** (your TODO in `project2.burst_average`). The full cache
    is about 340 MB: three float64 four-plane means plus frame 0. GitHub refuses files over
    100 MB. Options:
    (a) Don't commit it. Share it on Google Drive next to the raw images and link it in the
    README, so a grader downloads one file and skips the raw reads. This is my recommendation.
    (b) Commit only the float32 `mean` (about 49 MB). It still bloats the history permanently.
    (c) Commit a small crop, e.g. 512 × 512 per plane (about 4 MB), good for a demo or a test
    run but not for the reported numbers. _Answer:_ Hmm, I want to go with option a, but I think
    the professor said something about doing at least option c. My `output/` folder is already
    hosted in Google Drive and symlinked to the root of this repo so technically option a is
    already done. The professor did ask for something like option c. In his own words (which
    are referring to the entirety of Project 2, not just Part 0)"

    ```
    Commit enough to run on. One full raw frame is about 11 MB and covers the full-resolution pipeline and the detector stage.

    For the burst work, save a 512 by 512 crop of your 16 frames as a .npy file. That's 8 MB and it exercises the alignment, the averaging, and the training.
    Your one-command reproduction should run on these, not on the full set.

    Aim to keep the whole repository under 100 MB.
    ```

    _Reply:_ Agreed: (c) as he describes it, and (a) is already true through the Drive-hosted
    `output/`. Implemented: the one command (`uv run python project2.py`) now runs on
    `sample_data/` by default, and `--data full` is your run on everything. The TODO in
    `burst_average` is replaced by a note saying why the full cache isn't committed. ✅

15. **Detector scenes: selection, lighting, and the committed frame.** A small table would settle
    three things at once: which 10–20 scenes to use, which white balance each gets, and the
    README description. Proposed `misc/detector_scenes.csv`, one row per file stem, with these
    columns:
    - `stem`
    - `use` (y/n)
    - `lighting`: one of the P1 rounds (florescent, led, incandesent, cloudy, shade), or `other`
      for mixed, sun or night
    - `objects` (COCO names: person, car, chair, bottle, cup, laptop, dog, ...)
    - `hard` (dim / backlit / high ISO / none)

    I can write a script that pre-fills `stem`, ISO and shutter from the files, so you'd only
    add the rest. White balance per scene would then be the P1 gains for its round, and
    gray-world for `other`.
    Separately: which scene goes into `sample_data/`? `make_sample_data.py --scene <stem>`
    picks it; by default it takes the first file. A scene with several COCO objects and some
    difficulty makes the best demo. _Answer:_ A script that pre-fills what it can would be great.
    I can fill in the rest. _Counter-question:_ Does "which scene goes into `sample_data/`" mean "which detector
    scene photo should be committed"? This is the first I am learning about COCO (possibly a hint
    that this 10 week course has more than 10 weeks of material in it...) so I am going to research
    it a little. Main website: https://cocodataset.org/#home List of classes (0-index): https://gist.github.com/AruniRC/7b3dadd004da04c80198557db5da4bda
    _Reply:_ Yes: which detector photo gets committed. `make_sample_data.py` took the first file by
    default, so it's `APC_0689`. If another scene makes a better demo, rerun with `--scene <stem>`.
    A file stem is the file name without its extension: `APC_0689.dng` and `APC_0689.JPG` share
    the stem `APC_0689`, which is how a raw file is paired with its JPEG.
    On [[COCO]]: it is the dataset the off-the-shelf detectors were trained on. Its 80 object
    classes are the only things such a detector can name, which is why the assignment lists
    people, cars, chairs, bottles, cups, laptops and dogs. One gotcha: torchvision numbers the
    classes 1–90 with gaps (the original paper IDs), not 0–79 like your gist. Use the names that
    come with the weights, not hand-typed indices.
    The table is ready: `uv run python make_sample_data.py --tables-only` writes
    `misc/detector_scenes.csv` for all 43 scenes. Fill in `use`, `lighting`, `objects`, `hard`,
    `notes`; re-running keeps what you typed. _Answer:_
    _Counter-questions:_ Should I label with the 1–90 numbers instead of names? What does `use` mean?
    _Reply:_ Type either. `parse_objects` accepts names (any case) and 1–90 numbers, separated by
    `;`. I'd still lean toward names, because of how mistakes behave. A typo'd name (`dgo`) is
    caught. A slipped digit (47 → 48) is a valid number for a different class (cup → fork) and
    would pass silently. Gap numbers such as 12 are rejected too. `--tables-only` now runs this
    check and prints a `CHECK` line for every bad entry, so typos can't survive.
    For reference, `my_library/coco.py` holds the full 1–90 list (verified against torchvision).
    `use` = y if the scene is one of the 10–20 in the detector comparison, n if you leave it out.
    Typical reasons for n: no COCO object in it, a near-duplicate of another scene, or too many
    easy scenes. Yes, `objects` holds those COCO classes, and only the ones actually visible.

16. **Flat-field path.** You wrote `images/Project3/linearity`; everything else lives under
    `images/iPhone16/Lightroom/`, so `LINEARITY_DIR` is
    `images/iPhone16/Lightroom/Project3/linearity`. Which is right? If it's the first, pass
    `--linearity images/Project3/linearity` or change the constant. The flats must be the white
    flat-field pairs taken with the current Lightroom profile, consecutive by file name, one ISO.
    _Answer:_ You're right, they are in `images/iPhone16/Lightroom/Project3/linearity`; I was tired
    at 4 am. They fit the requirements you listed above.
17. **21 detector scenes.** The assignment asks for 10–20 and 21 are marked `use = y`. Keep 21
    (one over, easy to defend) or drop one near-duplicate? _Answer:_ I answered this question and
    my answer was moved to the answer for question 19, which didn't exist when I answered this
    question. That is concerning... Here is the original answer: "I'll take one out. BTW, my SIL said the lighting was LED."
18. **Photon transfer failed: 53 files in `Project3/linearity`.** P1's `measure_ptc` needs
    consecutive pairs, so an odd count means one stray or unpaired frame. Which file is extra
    (a test shot, or a pair with one frame missing)? Move it out of the folder and rerun
    `--calibrate`. _Answer:_ I probably took three when I meant to take two. I don't have a good
    program on my computer that easily shows shutter speed and using the Lightroom app is a pain
    (and never shows file names so I have to guess). Do you know of any good apps for Mac that
    let me view the metadata of a bunch of image files? Bonus points if it also shows an RGB histogram.
    _Reply:_ Free options on a Mac:
    - **XnView MP**: a browser with a metadata panel and an RGB histogram, and it shows file names.
    - **Adobe Bridge**: also free; good metadata columns; its histogram lives in Camera Raw.
    - **exiftool** (`brew install exiftool`): best for exactly this question. In
      `images/iPhone16/Lightroom/Project3/linearity`, run
      `exiftool -T -FileName -ExposureTime -ISO *.dng`. Equal neighboring exposure times show
      the pairs, and an odd run of three is the extra frame.
      _Answer:_ Found the unpaired flat field with exiftool and removed it. ✅ Rerun `--calibrate`
      for the PTC.
19. **Lens shading at 0.21 in the corners.** All four channels fall to 21% of the center. Does
    that match Project 1's shading measurement (same camera, older profile)? If P1 saw much less
    falloff, the flat target or its lighting wasn't uniform, and the map would also be
    correcting the light. Then the "lens shading removed" cost of 9.9 dB says more about the
    flats than the lens. _Answer:_

---

## Decisions and verification

Source material for the one-page decisions-and-verification statement. The assignment grades it
"on the honesty and depth of your verification, not on how little AI you used". Add a row
whenever a choice is made or a check is run.

### Decisions

| Decision                                                                                                                                                                                        | Why                                                                                                                                                                                                                                                                                                                            | Rejected alternative                                                                                                | Where                                                                              |
| :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------ | :--------------------------------------------------------------------------------- |
| Demosaic ground truth from the **averaged** burst, 2×2 blocks → (R, (G1+G2)/2, B)                                                                                                               | The assignment's construction: no color is interpolated, and averaging pushes the noise below the interpolation error                                                                                                                                                                                                          | Single-frame reference (its noise is 20–26% of the MSE and penalizes MHC)                                           | `project2.run_part0`                                                               |
| Average the four Bayer planes separately, all aligned with one shift measured on G1                                                                                                             | A scene translation moves every half-resolution plane by the same amount, so no full-resolution intermediate is needed                                                                                                                                                                                                         | Aligning a demosaiced image, which would put interpolation into the reference                                       | `burst.average_burst_planes`                                                       |
| ISO 2000 burst for the Part 0 reference                                                                                                                                                         | Measured noise share of MSE is 1%, so quiet enough (Q12)                                                                                                                                                                                                                                                                       | Switching to ISO 64 (kept as an optional cross-check)                                                               | `DEMOSAIC_BURST_DIR`                                                               |
| Linear light unclipped while averaging; clipped to [0, 1] only after                                                                                                                            | Clipping noise below black before averaging biases dark pixels upward                                                                                                                                                                                                                                                          | Clipping each frame                                                                                                 | `burst.mosaic_to_rggb_planes`                                                      |
| MHC output scored unclipped; 4-px margin                                                                                                                                                        | Overshoot is part of MHC's error; the margin is twice the 5×5 kernel reach (HW5)                                                                                                                                                                                                                                               | Clipping MHC, which would hide its ringing                                                                          | `DEMOSAIC_MARGIN`                                                                  |
| Uncertainty of a single-image metric = standard error over 6×8 tiles; method differences paired by tile                                                                                         | The assignment wants an uncertainty on every number, and one image has no repeats. Tiles measure how much the number depends on scene content                                                                                                                                                                                  | Reporting no uncertainty; bootstrap over pixels (ignores spatial clustering of errors)                              | `metrics.py`                                                                       |
| SSIM with Wang et al. (2004) settings: 11×11 Gaussian, σ 1.5, K1 0.01, K2 0.03                                                                                                                  | The published definition, so numbers compare with the literature                                                                                                                                                                                                                                                               | scikit-image defaults (7×7 uniform window)                                                                          | `metrics.ssim_with_uncertainty`                                                    |
| Black level 527.45 DN measured in P1, not the 528 DN file tag                                                                                                                                   | Measured beats declared                                                                                                                                                                                                                                                                                                        | The DNG tag                                                                                                         | `BLACK_LEVEL_DN`                                                                   |
| Every input checked against the P1 camera's LensModel                                                                                                                                           | All calibration constants belong to one camera                                                                                                                                                                                                                                                                                 | Trusting folder names                                                                                               | `check_lens`                                                                       |
| One command runs on the committed sample; `results2.json` only from `--data full`                                                                                                               | Prof. McNames' data notes; sample numbers must never overwrite reported ones                                                                                                                                                                                                                                                   | Committing the 340 MB cache or every frame                                                                          | `--data`, `resolve_paths`                                                          |
| Sample burst crop stored as raw DN (uint16), RGGB phase, most-detailed unclipped window                                                                                                         | Every stage from black level on can still run and be ablated on it; uniform layout                                                                                                                                                                                                                                             | Saving linear light (black level would already be baked in)                                                         | `sample_data.export_burst_crop`                                                    |
| Still-life WB and CCM from the cloudy charts: mean of 7 charts, sd as uncertainty                                                                                                               | The still life was shot under cloudy skies (Q13)                                                                                                                                                                                                                                                                               | One round's pooled matrix (cloudy1 and cloudy2 differ by up to 0.09)                                                | `calibration.white_balance_gains`, `color_matrix`                                  |
| Noise model per ISO from one burst frame against the mean of the OTHER frames (leave-one-out)                                                                                                   | Scene-free with no spatial assumption, so Lightroom's neighbor correlation can't bias it; leave-one-out keeps the two noises independent                                                                                                                                                                                       | `dm.estimate_noise_model` (assumes neighbors share the scene; still used for single photographs)                    | `burst.noise_model_from_burst`                                                     |
| Detector labels typed as COCO names, validated; numbers accepted                                                                                                                                | A typo'd name fails loudly, while a mistyped number would silently become another class                                                                                                                                                                                                                                        | Free text                                                                                                           | `coco.parse_objects`                                                               |
| Denoise on the four Bayer planes just before demosaicing, not after                                                                                                                             | The only place the Poisson-Gaussian model is exact per pixel; MHC would amplify the noise first (HW5)                                                                                                                                                                                                                          | The assignment's listed order (after demosaic), where noise is correlated between neighbors and channels            | `isp.nlm_denoise_planes`                                                           |
| Generalized Anscombe transform before NLM, with every gain applied so far folded into the noise model                                                                                           | NLM assumes the same noise everywhere; shot noise grows with signal and shading/WB gains vary by channel and position                                                                                                                                                                                                          | One global strength on linear data                                                                                  | `isp.vst_forward`, gain tracking in `run_pipeline`                                 |
| NLM strength h = 2 noise sd, chosen on synthetic data with known truth                                                                                                                          | Never tune on the scored images. Sweep: h = 2–2.25 best on three texture scales; h = 1 (first guess) barely filters with four channels in the patch distance                                                                                                                                                                   | Tuning h on the still life                                                                                          | `isp.NLM_H`, `test_nlm_default_strength_beats_weaker_and_stronger`                 |
| Ablation truth = the correct pipeline without denoising, on the mean of the n − 1 other frames; test = frame 0; one exposure for all                                                            | Real data only. Independent noise in truth and test. A fixed exposure makes brightness changes count as errors                                                                                                                                                                                                                 | Simulated scenes (lecture 7's approach)                                                                             | `project2.run_part_a`                                                              |
| Add a clean-input column to the ablation                                                                                                                                                        | The truth is the correct pipeline's own output, so changes to demosaicing and WB order are partly scored for differing from it; running each change on the clean mean shows how much                                                                                                                                           | Reporting the costs alone                                                                                           | `partA_ablation.csv`                                                               |
| Saturation cap after WB = the smallest gain any channel received at that position                                                                                                               | Clipped highlights come out neutral, and corner highlights lifted by shading correction are not cut off                                                                                                                                                                                                                        | Capping at 1 (psu.isp), which clips legitimate corner highlights                                                    | `isp.saturation_cap`                                                               |
| Sharpen-first ablation filters each Bayer plane separately                                                                                                                                      | Unsharp masking across different color sites would add color artifacts unrelated to the question (what does raw sharpening cost?)                                                                                                                                                                                              | Sharpening the interleaved mosaic                                                                                   | `isp.unsharp`                                                                      |
| Shading map stored at 1/8 resolution, per channel, normalized to its own center                                                                                                                 | Shading is smooth; a small map removes PRNU and noise, fits in the repository (~0.8 MB), and leaves center color to WB                                                                                                                                                                                                         | Full-resolution map (49 MB)                                                                                         | `calibration.shading_maps`                                                         |
| Read-noise term b < 0 clamped to 0 for the denoiser, reported as measured                                                                                                                       | A negative variance is meaningless; the bins don't resolve the floor at ISO 2000                                                                                                                                                                                                                                               | Hiding the negative fit                                                                                             | `run_part_a`                                                                       |
| Hot pixel = statistically elevated (6 robust sd of the 12-frame means) AND visible in one frame (> 5 × that channel's read noise); statistical-only pixels recorded as "warm", never corrected  | The spread of a 12-frame mean is ~0.5 DN at ISO 64, so 6 sd alone flagged pixels 3 DN above black, invisible in any photograph; correcting them only replaces real detail with a median                                                                                                                                        | One statistical threshold (flagged 5660 and 805, max 26 DN)                                                         | `calibration.hot_pixels`                                                           |
| Part B denoises the 4 Bayer planes in the variance-stabilized domain, input ÷ 32                                                                                                                | Unit noise at every brightness and ISO, so one model covers every ISO and is compared with NLM at the same place, in the same domain, with the same noise model                                                                                                                                                                | Denoising demosaiced RGB (correlated noise, no exact model); one model per ISO                                      | `learned.stabilize`, `learned_denoise_planes`                                      |
| Clean training scenes: the 19 detector-folder frames at ISO ≤ 200, binned 2 × 2 within each plane                                                                                               | Never the test scene (no leakage). Binning cuts their own noise variance by 4, so targets are much cleaner than inputs are noisy; the price is training at half scale                                                                                                                                                          | The still life's other bursts (same scene as the test); unbinned low-ISO frames                                     | `learned.clean_planes_from_raw`                                                    |
| Noise model per burst from its LAST frame; scored frames 0–3, each against the mean of all the others, brightness-matched                                                                       | The noise level that sets training and denoising never comes from a scored frame; the light's drift isn't the denoiser's error                                                                                                                                                                                                 | Fitting on frame 0 (Part A's convention), which is scored here                                                      | `learned.burst_pairs`                                                              |
| Part B display metrics use Part A's render without sharpening; uncertainty = frame-to-frame se ⊕ tile sd                                                                                        | Sharpening would score the sharpener. Frames are independent noise repeats (that part shrinks with more frames); every frame shows the same scene (that part doesn't)                                                                                                                                                          | Raw-domain PSNR only (also reported)                                                                                | `project2.summarize_pairs`                                                         |
| Sample runs load the committed model; only `--data full` writes `models/`                                                                                                                       | The one-command reproduction gets the real model without training; a demo-trained sample model can never overwrite it                                                                                                                                                                                                          | Training on every run                                                                                               | `--model`, `--retrain`                                                             |
| Train at ISO 200, 1000 and 2000, even though the ISO 200 targets are noisier than ideal                                                                                                         | Lecture lesson: a denoiser performs poorly on noise it has never seen. Dropping 200 would weaken it on exactly the levels the test covers; noisy targets at 200 (source noise about a quarter of the added noise) are the stated, smaller cost. ISO 64 and 80 stay outside training: a measured test of unseen (gentler) noise | Training only at 1000 and 2000, where the sources are clearly cleaner                                               | `learned.TRAIN_ISOS`                                                               |
| LPIPS on its own tile grid, every tile at least 64 px                                                                                                                                           | AlexNet can't see a tile under 31 px, and a few dozen pixels say little about perception; the PSNR/SSIM grid is coarsened only where needed (unchanged on the full run's 1024 px crops)                                                                                                                                        | The PSNR/SSIM tile grid as is                                                                                       | `learned.lpips_slices`                                                             |
| Printouts are never fatal: an over-wide table prints anyway, with a note on stderr; the end-to-end tests fail if any table is over-wide                                                         | Repeating minutes of training for a cosmetic problem is far worse than a wide line (your call). stderr keeps redirected logs clean while the terminal shows the note                                                                                                                                                           | Raising (the old behavior); only bumping WIDTH (the table was 111 wide, not 102)                                    | `report.table`; `test_report_table_aligns_columns_and_flags_width_without_failing` |
| Read-noise uncertainty propagated with the slope-intercept covariance, exactly as Project 1                                                                                                     | r = sqrt(b) / a; slope and intercept of a fit are anti-correlated, and leaving the covariance out understates the uncertainty (by about 30% in the Monte Carlo test)                                                                                                                                                           | The uncorrelated `hypot` form first used in Part B                                                                  | `burst.electrons_from_model`                                                       |
| Denoiser runtime: wall time per call on the scored crops (first call reported apart), training patches/s with progress printing timed separately, peak resident memory and GPU allocator memory | Cheap to collect while scoring; separates one-time warm-up and console output from the work itself. Part C measures the exported model's latency properly                                                                                                                                                                      | Timing the whole Part B run                                                                                         | `project2.runtime_summary`, `partB_runtime.csv`                                    |
| Correct each image with the dark-frame defects of its nearest ISO (plus flat-field defects)                                                                                                     | Hot pixels grow with gain; another ISO's list is the wrong one (the union put 5954 into the ISO 2000 still life)                                                                                                                                                                                                               | The union over ISOs                                                                                                 | `calibration.local_defects`                                                        |
| Noise2Noise after the required parts (reminder at step 4b); GPU latency on the Mac's MPS                                                                                                        | Points and time (Q8, Q9); you asked for MPS instead of Orca or CPU only                                                                                                                                                                                                                                                        | Orca GPU                                                                                                            | —                                                                                  |
| Part C's pipeline uses the Part B DnCNN as its denoiser (`--partc-denoiser nlm` for NLM)                                                                                                        | Part C is about deploying the learned stage; Part B shows where it beats NLM (pending your full run)                                                                                                                                                                                                                           | NLM only                                                                                                            | `--partc-denoiser`                                                                 |
| Two references for the detector: the phone JPEG (box agreement) and the hand labels (classes found)                                                                                             | Neither is ground truth. The phone JPEG says "like a tuned commercial ISP"; the labels say "the objects that are really there" and don't favor any ISP                                                                                                                                                                         | Phone JPEG only                                                                                                     | `my_library/detector.py`                                                           |
| Agreement = 2 × matches / (n_mine + n_phone), same class and IoU > 0.5, greedy by score; scenes where neither detects anything left out                                                         | Symmetric (F1/Dice); one number per scene, so mean ± se over scenes. Greedy-by-score is COCO's rule                                                                                                                                                                                                                            | Recall against the phone only (ignores extra detections); counting empty scenes as perfect                          | `det.agreement`                                                                    |
| Every version shrunk to a 1344-px long side, then turned and cropped to exactly the phone JPEG's view (search over turns, width ratio and offset by template matching; refined to the pixel) | The JPEG is a 16:9 (sometimes zoomed) crop of the 4:3 sensor; cropping keeps objects' shapes and puts every version's boxes in the JPEG's coordinates. Faster R-CNN resizes to an 800-px short side anyway | Turning only and resizing to the JPEG's shape (the first version: it squashed 4:3 into 16:9) | `det.find_alignment`, `to_reference_frame` |
| Stage-removal versions share the full pipeline's exposure; "raw minimal" has none                                                                                                               | A version differs from my ISP only by the stage it leaves out; raw minimal is the assignment's "nothing else"                                                                                                                                                                                                                  | Re-exposing each version                                                                                            | `project2.detector_versions`                                                       |
| Part C saves after every scene and resumes                                                                                                                                                      | Your rule: no long run should lose finished work                                                                                                                                                                                                                                                                               | One write at the end                                                                                                | `run_part_c`, `--recompute`                                                        |
| `APC_0836` removed from Part C (Dec 4) | It was one of the DnCNN's 19 training frames and shows the same yard as the still life N2N trained on, so the networks would denoise a scene they had learned | Keeping it and footnoting the overlap | `misc/detector_scenes.csv` (`use = n`) |
| Noise2Noise input = frame i unresampled; target = frame i+1 moved onto frame i's grid                                                                                                           | The test input is an unresampled frame, so the network must learn that noise. Resampling only smooths the target's noise, which leaves its mean (what N2N learns) unchanged                                                                                                                                                    | Pairing two aligned frames (both resampled: input noise unlike the test's)                                          | `learned.n2n_pairs`                                                                |
| N2N training windows left and right of the test crop, at the supervised model's ISOs, frames 0–4 excluded                                                                                       | No training pixel or frame is scored; ISO 64 and 80 stay unseen for both learned models, so the comparison is like for like                                                                                                                                                                                                    | Training on the test crop's other frames (the network would learn the test scene: done only on the sample, flagged) | `project2.n2n_sources`                                                             |
| N2N in the stabilized domain, as the supervised model                                                                                                                                           | Same domain, loss and network, so the only difference is the target. Stated caveat: the transform is nonlinear, so a stabilized noisy target's mean is slightly off the stabilized clean value at the lowest counts                                                                                                            | A linear-domain loss with an inverse transform in the graph (more code, different loss from the supervised model)   | `learned.n2n_pairs` docstring                                                      |
| Brightness of a noisy target against a noisy input by a ratio of sums                                                                                                                           | Unbiased to first order; least squares against a noisy reference is biased low by c²/(c² + var)                                                                                                                                                                                                                                | `noise_iso.frame_gains` (fine for a burst mean, biased for one frame)                                               | `learned.pair_gains`                                                               |

### Verification

| Check                                                                         | Compared against                                                                                                        | Result                                                                                                                                                 | Where                                                                 |
| :---------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------- |
| `planes_to_rgb` builds the 2×2 reference                                      | HW4 `quarter_rgb` (independent code)                                                                                    | Equal to 1e-15                                                                                                                                         | `test_part0.py`                                                       |
| Re-mosaicking reproduces the reference's own sites                            | `dm.assert_round_trip`, bit for bit                                                                                     | Runs on every Part 0 call                                                                                                                              | `score_demosaicers`                                                   |
| Residual noise from the even/odd half split                                   | Analytic σ/√N, odd N included                                                                                           | Within 2% (std), 3% (MAD)                                                                                                                              | `test_part0.py`                                                       |
| PSNR value and tile uncertainty                                               | `dm.psnr`; analytic `psnr_sampling_error` for white noise                                                               | Exact; uncertainty within its own sampling error                                                                                                       | `test_part0.py`                                                       |
| SSIM                                                                          | Closed form C2 / (σ²(1 − Σw²) + C2) for noise on a flat field                                                           | Within 0.03                                                                                                                                            | `test_part0.py`                                                       |
| Paired difference cancels shared variation                                    | Synthetic errors with a shared amplitude map                                                                            | Paired sd < 0.2 × unpaired                                                                                                                             | `test_part0.py`                                                       |
| Burst alignment and averaging                                                 | Synthetic burst with known shifts                                                                                       | Shifts within 0.06 px; scene recovered                                                                                                                 | `test_part0.py`                                                       |
| The assignment's claim that a single-frame reference ranks MHC below bilinear | Synthetic scene with known truth (lecture 7's `psu.build_scene`)                                                        | Reproduced: sign flips with averaging                                                                                                                  | `test_part0.py`                                                       |
| The same claim on real data                                                   | ISO 2000 burst, full frame                                                                                              | Moves 0.22 dB toward MHC but doesn't flip (−0.30 → −0.08 dB)                                                                                           | `misc/project2_full_data_output.txt`                                  |
| Noise left in the real reference                                              | √N scaling                                                                                                              | Ratio 5.29 vs √20 = 4.47; explained under Talking points                                                                                               | Part 0 output                                                         |
| Crop phase is RGGB for every camera layout                                    | Color-coded mosaics, all four CFA patterns                                                                              | Exact                                                                                                                                                  | `test_part0.py`                                                       |
| Crop equals the same pixels of the full frame                                 | Full-frame planes                                                                                                       | Exact                                                                                                                                                  | `test_part0.py`                                                       |
| End-to-end runs, full and sample                                              | `results2.template.json` validation; a rerun from cache                                                                 | Valid; identical numbers; sample never touches `results2.json`                                                                                         | `test_part0.py`                                                       |
| Sample run on the real crop                                                   | Your run on your machine                                                                                                | Same numbers to every printed digit                                                                                                                    | `misc/project2_output.txt`                                            |
| COCO class list (typed by hand)                                               | torchvision's weight metadata                                                                                           | Identical (all 91 entries)                                                                                                                             | `test_sample_data.py`                                                 |
| Camera → linear sRGB matrix                                                   | colour-science applied step by step (XYZ, Bradford D50 → D65, sRGB)                                                     | Equal to 1e-10                                                                                                                                         | `test_calibration.py`                                                 |
| Dark-frame analysis                                                           | Synthetic frames with known black, read noise, FPN, 3 hot pixels                                                        | Exactly the planted pixels; black ±0.15 DN, read 3%, FPN 15%                                                                                           | `test_calibration.py`                                                 |
| Shading map                                                                   | Synthetic vignette with 1% noise                                                                                        | Within 0.02 after the 1/8 round trip                                                                                                                   | `test_calibration.py`                                                 |
| Leave-one-out noise model                                                     | Poisson-Gaussian burst with known a, b                                                                                  | a within 3%, b within 15%                                                                                                                              | `test_calibration.py`                                                 |
| Variance-stabilizing transform                                                | Analytic: unit variance at every level                                                                                  | sd 1 ± 0.03 at four levels                                                                                                                             | `test_isp.py`                                                         |
| NLM on planes, with and without a gain map                                    | Synthetic truth                                                                                                         | RMSE × 0.50                                                                                                                                            | `test_isp.py`                                                         |
| OpenCV 16-bit NLM vs. the count scale                                         | The same noise encoded at S = 100 and 1000                                                                              | Same result                                                                                                                                            | `test_isp.py`                                                         |
| Uniform gray through the pipeline                                             | Analytic sRGB value                                                                                                     | Equal to 1e-5                                                                                                                                          | `test_isp.py`                                                         |
| Black level after shading                                                     | Analytic pedestal black (1/S − 1) / span                                                                                | Exact                                                                                                                                                  | `test_isp.py`                                                         |
| White balance order                                                           | Bilinear: exact commute. MHC on a neutral edge                                                                          | Bilinear identical; MHC balance-first 0.63× the error                                                                                                  | `test_isp.py`                                                         |
| Defect correction                                                             | Planted defects, a second pass                                                                                          | Within 0.02 of truth; idempotent                                                                                                                       | `test_isp.py`                                                         |
| Constant image through both demosaicers (the assignment's first example) | A flat color (0.2, 0.5, 0.8) re-mosaicked; bilinear and MHC, even (10 × 14) and odd (7 × 9) sizes; the pipeline's `demosaic_planes` on four flat planes | Exact: bilinear 1e-15 and MHC 1e-14 border included; `demosaic_planes` 1e-6 on the interior (4 px margin) only | `test_demosaic.py`, `test_isp.py` |
| Unsharp mask passes a constant (why sharpening before and right after black level score alike) | The same texture with and without the black-level offset | Equal within 2e-3 | `test_isp.py` |
| Part A end to end                                                             | Synthetic 16-frame sample                                                                                               | Table, LaTeX, figures, results; skipping black level is the largest cost                                                                               | `test_isp.py`                                                         |
| Synthetic training noise                                                      | Analytic Poisson-Gaussian mean x and variance a·x + b at three levels                                                   | Within 0.3% and 2%                                                                                                                                     | `test_learned.py`                                                     |
| Sampler in the network's domain                                               | Analytic: input − target sd = 1/32 at two ISOs                                                                          | Within 3%                                                                                                                                              | `test_learned.py`                                                     |
| 2 × 2 binning                                                                 | Analytic: white-noise variance ÷ 4                                                                                      | Within 2%                                                                                                                                              | `test_learned.py`                                                     |
| 4-channel DnCNN                                                               | Parameter formula `dncnn_params`; HW7 1-channel default unchanged                                                       | Exact                                                                                                                                                  | `test_learned.py`                                                     |
| Short training on synthetic textures                                          | Fresh noise, known truth; save/load round trip                                                                          | Error 0.45× the input's; identical after reload                                                                                                        | `test_learned.py`                                                     |
| Test pairs                                                                    | Truth = mean of the other frames exactly; last frame never scored; a recovered; 2% drift divided out                    | Exact; a within 8%; gain within 0.003                                                                                                                  | `test_learned.py`                                                     |
| Reference residual noise                                                      | Analytic σ / √(N − 1)                                                                                                   | Within 3% (std), 4% (MAD)                                                                                                                              | `test_learned.py`                                                     |
| Detail verdict                                                                | Identity → faithful, blur → erased, added texture → fabricated                                                          | All three                                                                                                                                              | `test_learned.py`                                                     |
| Part B end to end                                                             | Synthetic burst + clean scene, empty calibration                                                                        | Tables, figures, results; the committed model path untouched                                                                                           | `test_learned.py`                                                     |
| LPIPS tile size                                                               | torchvision's AlexNet layers through LPIPS's third slice (no weights needed)                                            | 31 px passes, 30 px fails                                                                                                                              | `test_learned.py`                                                     |
| LPIPS path in every environment                                               | A stand-in LPIPS with AlexNet's 31 px limit in the end-to-end test                                                      | Reproduces your crash on the old code; passes with the fix; perceptual results written                                                                 | `test_learned.py`                                                     |
| Read-noise uncertainty                                                        | Monte Carlo draws from the fit's covariance                                                                             | Propagated sd within 3% of the draws; the no-covariance form is off by more than 15%                                                                   | `test_calibration.py`                                                 |
| Runtime bookkeeping                                                           | A progress callback that sleeps; a scores table with a slow first call                                                  | Progress time kept apart; first call left out of the median                                                                                            | `test_learned.py`                                                     |
| Calibration end to end (your crash)                                           | Fake dark frames at two ISOs + flats, per-channel black level, redirected `calibration/`                                | Planted hot pixel found at both ISOs; uniform flats give shading 1 ± 0.001; failed PTC doesn't stop the rest                                           | `test_calibration.py`                                                 |
| Hot-pixel rule on your real dark frames                                       | Each flagged pixel's excess against 5 × the channel's single-frame read noise                                           | ISO 64: 812 → 0 (none above 7 DN); ISO 2000: 5660 → about 108 (none above 26 DN). Removing defect correction cost +0.01 ± 0.00 dB in the full ablation | `calibration/defect_pixels.csv`, `misc/project2_full_data_output.txt` |
| Hot vs. warm classification                                                   | Synthetic dark series: one pixel 60 DN up, one 9 DN up (read noise 3 DN)                                                | Hot and warm, respectively                                                                                                                             | `test_calibration.py`                                                 |
| Defects of the nearest ISO, never warm                                        | Table with ISO 64, ISO 2000, warm and flat-field rows                                                                   | ISO 1600 → the 2000 list + flat; ISO 80 → the 64 list + flat                                                                                           | `test_calibration.py`                                                 |
| Flat-field mean with a per-channel black level                                | Analytic vignette, frames too dark and clipped mixed in                                                                 | Only the two good frames used; vignette within 0.005                                                                                                   | `test_calibration.py`                                                 |
| NLM on the real crop (diagnostic, not tuning)                                 | Raw-plane RMSE against the leave-one-out mean                                                                           | Stabilized noise sd 1.03 (MAD) to 1.10; neighbor correlation 0.02; NLM removes only ~2% of the RMSE at any strength                                    | Talking points                                                        |
| Printed paths never absolute                                                  | Paths outside the repo, symlinked `output/`                                                                             | Name only / `output/...`                                                                                                                               | `test_sample_data.py`                                                 |
| MHC kernels, all four filters                                                 | Malvar, He & Cutler (2004) coefficients (×1/8), tap by tap (theory review)                                              | Identical                                                                                                                                              | `demosaic.mhc_full_kernels`                                           |
| VST with gains, and its algebraic inverse                                     | var(gx) = (g a)(gx) + g² b; Jensen bias of the inverse (theory review)                                                  | Correct; inverse bias ≈ −a/4 ≈ 1.5 × 10⁻⁴ of full scale at ISO 2000, as the docstring claims                                                           | `isp.vst_forward`, `vst_inverse`                                      |
| Noise algebra: leave-one-out, half split, frame 0 vs. the full mean           | Derivation (theory review)                                                                                              | Correct, including var = s²(1 − 1/N)                                                                                                                   | `burst.half_split_sigma`, `noise_model_from_burst`, `run_part0`       |
| Read noise, two independent routes (ISO 200, R14)                             | Dark frames (rms temporal sd) vs. flat-field photon transfer √c                                                         | Printed by `--calibrate`; expect ≈ 2.26 DN (the dark-frame model predicted 2.31)                                                                       | `calibration/dark_frames.csv`, `calibration/noise_model.csv`          |
| K from k × k block means (R1)                                                 | Analytic k² var(block mean) for white noise and for 3 × 3 binomial-filtered noise                                       | White: equal K at k = 1…16 within 6%. Filtered: K_1 = 0.14 K (Σh²), then 0.39, 0.66, 0.82, 0.91 K at k = 2…16, all within 8%                           | `tests/test_noise_iso.py`                                             |
| Neighbor correlation of the scene-free difference (R1)                        | White noise (0 within 4 SE); binomial filter, analytic 2/3 (row, column) and 4/9 (diagonal)                             | Matched within 0.03; a few huge outliers don't move it                                                                                                 | `tests/test_noise_iso.py`                                             |
| Frame 0 brightness matching (R13)                                             | Synthetic burst with frame 0 1.5% brighter                                                                              | Gain recovered within 0.001; K within 7% at every block size                                                                                           | `tests/test_noise_iso.py`                                             |
| Noise of resampled white noise (R1)                                           | Two bilinear shifts in a row: variance = sum of squares of the convolved 2-tap kernels, per axis                        | Within 3%, one shift, two shifts, whole pixels                                                                                                         | `test_noise_iso.py`                                                   |
| Noise model with the truth moved, not the frame (R1)                          | Burst shifted 0.3 px: old fit reads a × 0.34 (analytic); new fit                                                        | Old within 20% of a × 0.34; new within 8% of a                                                                                                         | `test_learned.py`                                                     |
| Whiteness on flat-field pairs (R1)                                            | White: equal K at every k, ρ = 0; binomial-filtered: K₁ = Σh² K, K₁₆ = 0.91 K (analytic)                                | Within 8–10%                                                                                                                                           | `test_noise_iso.py`                                                   |
| Analog ISO                                                                    | ISO / 2^BE: 2000 / 2^2.21 = 432.2                                                                                       | Exact                                                                                                                                                  | `test_noise_iso.py`                                                   |
| Fixed-b noise fit (R14)                                                       | Lit scene, small b: free fit can't resolve b (b_sd > b); fixed b at the truth; b_sd propagated into a                   | a within 2%; var(a) and cov(a, b) match the formula to 1e-6                                                                                            | `test_calibration.py`                                                 |
| Read-noise SE from dark frames (R14)                                          | Noise alternating 3.0 / 3.3 DN between frames: SE = sd(σ_k²)/√N/(2 read), analytic 0.045 DN                             | Within 30%; steady noise gives < 0.2 × that                                                                                                            | `test_calibration.py`                                                 |
| Read-noise floor lookup (R14)                                                 | Exact ISO only; b = rms² / span²                                                                                        | Exact; None for a missing ISO                                                                                                                          | `test_calibration.py`                                                 |
| Co-sited 2×2 reference (R3)                                                   | Band-limited scene sampled at the four Bayer sites; white noise                                                         | R and B equal the scene at the block center within 0.002; G untouched; noise sd unchanged within 2%                                                    | `test_part0.py`                                                       |
| Truth residual noise from a half split (R4)                                   | σ/√(n − 1); ceiling change 10 log10(14/6) between 7 and 15 frames                                                       | Raw within 6%; ceiling within 0.3 dB                                                                                                                   | `test_part0.py`                                                       |
| Clean-input column and truth ceiling, end to end (R2, R4)                     | Synthetic Part A sample                                                                                                 | Baseline clean > 45 dB; ceiling above every row                                                                                                        | `test_isp.py`                                                         |
| Black level and its uncertainty (R5)                                          | Integer DN frames, true black 527.37, frame-wide offset sd 0.2 DN                                                       | Black off the 1/N grid and within 4 SE; SE within 60% of the analytic 0.058 DN                                                                         | `test_calibration.py`                                                 |
| DNG NoiseProfile and BaselineExposure reader                                  | A TIFF written with known tags; a file without them                                                                     | Exact; None when absent                                                                                                                                | `tests/test_noise_iso.py`                                             |
| Box IoU                                                                       | torchvision.ops.box_iou on 600 random pairs                                                                             | Equal to 1e-12                                                                                                                                         | `test_detector.py`                                                    |
| Matching                                                                      | Constructed cases: class mismatch, low IoU, one-to-one, greedy order changing the count                                 | All as designed                                                                                                                                        | `test_detector.py`                                                    |
| JPEG alignment (turn, crop, zoom) | The same scene turned 0–3 times, cropped 16:9 (and zoomed 1.6×), other tone curve and size; an exact off-center crop; a square that must stay square; the real `APC_0689` | Every turn and width ratio recovered; aligned correlation > 0.98; exact offset (21, 37); no stretching; real frame centered crop at correlation 0.986 | `test_detector.py` |
| Detector classes                                                              | torchvision's weight metadata (no download)                                                                             | Identical to `coco.CATEGORIES`                                                                                                                         | `test_detector.py`                                                    |
| 4-channel ONNX                                                                | PyTorch float32 and float64 on an odd-sized input                                                                       | Within float32 rounding; real run 2.4e-7 vs 1.6e-7                                                                                                     | `test_detector.py`, Part C output                                     |
| Part C end to end                                                             | Synthetic neutral scene, a quarter-turned "phone JPEG", untrained DnCNN, stand-in detector                              | Turn found; tables, figure, ONNX, results; second run uses the per-scene cache                                                                         | `test_detector.py`                                                    |
| HW7 ONNX helpers after the C-channel change                                   | HW7's own tests                                                                                                         | Unchanged, passing                                                                                                                                     | `test_onnx_export.py`                                                 |
| Noise2Noise vs. supervised training                                           | Lehtinen et al. (2018): independent zero-mean target noise → about the supervised denoiser; same textures, noise, steps | N2N error < 0.7× the input's and < 1.6× the supervised error                                                                                           | `test_learned.py`                                                     |
| N2N pairs                                                                     | Synthetic burst with a 2% brighter frame                                                                                | Frames 0–4 excluded; input/target noise correlation < 0.03; drift divided out of targets, never inputs                                                 | `test_learned.py`                                                     |
| Gain estimate for two noisy frames                                            | Analytic regression dilution c²/(c² + var)                                                                              | Ratio of sums recovers 1.02; least squares reads low by the predicted factor                                                                           | `test_learned.py`                                                     |
| N2N windows vs. the test crop                                                 | Geometry                                                                                                                | Disjoint, inside the frame (also asserted at run time)                                                                                                 | `test_learned.py`                                                     |
| N2N target bias in the stabilized domain (R15) | Simulation, 2 × 10⁶ samples at x = 0.02, 0.1, 0.5: Poisson-Gaussian (ρ = 1) and Gaussian with ρ = 0.6; −ρa/4 | Within 15% at every level and both ρ | `test_learned.py` |
| Mean confidence over scenes (R16) | Scenes of 3 × 0.9 and 1 × 0.5: mean of scene means 0.7 (pooled would be 0.8) | Exact; SE over scene means; NaN with no detections | `test_detector.py` |
| Fourier shift (R17) | Band-limited pattern moved 0.3 px vs. the analytic pattern; white noise; round trip | Error < 0.02 (bilinear > 0.15); noise variance within 2%; noise factor 1 | `test_noise_iso.py` |
| Fourier truth does not favor smooth outputs (R17) | Burst of a band-limited texture shifted 0.3 px: clean scene vs. a bilinear-blurred copy, scored against each truth | Bilinear truth prefers the blurred copy; Fourier truth prefers the clean scene; a recovered within 10%, n_eff = n | `test_learned.py` |
| Part B with `--n2n` end to end                                                | Synthetic sample                                                                                                        | N2N rows scored; 4 frame pairs; committed model path untouched                                                                                         | `test_learned.py`                                                     |

### Failure modes found

- **Case-insensitive file system (macOS).** Probing `APC_0689.JPG`, then `.jpg`, reported a
  name that wasn't the file's own. Found by a test failing on your Mac but not on Linux. Fixed by
  matching the directory listing, with a regression test that simulates the case-insensitive
  disk.
- **Phase correlation on very smooth texture.** Sub-pixel shift errors reached 0.48 px on a
  heavily blurred synthetic scene, versus 0.03 px with finer texture. Found while writing the
  alignment test. The real burst has fine texture (grass, needles), and HW7 validated alignment
  on it.
- **A wrong assumption in a test.** Pairing does not shrink the uncertainty when two methods'
  errors are independent. The test was rewritten to model what pairing is for: shared
  difficulty.
- **An AI-written refactoring script.** It moved imports to the top of each file, inserted them
  in the middle of an expression in one test file, and broke the `pytest.importorskip` guards
  in two others. The test suite caught it before any patch went out, and the guarded files were
  fixed by hand.
- **Personal paths in committed logs.** Absolute paths, including the home directory, reached
  printed output. Fixed with `report.rel`, which is tested.

- **My first NLM strength was wrong.** I carried over h ≈ 1 noise sd from a 3-channel test; with
  four channels in the patch distance it barely filters. Caught by the synthetic test before
  anything ran on real data; a sweep set h = 2.
- **A claim in a docstring was too strong.** "Only balancing first keeps a neutral edge neutral"
  is false: no demosaicer keeps a sharp edge perfectly neutral. The test was rewritten to compare
  errors (0.63×), and the docstring says what was measured.
- **A sidecar schema change broke an older test.** New crop-position fields in the sample `.json`
  were required by Part A; the Part 0 test wrote an older sidecar. `part0_source` now treats a
  missing position as the whole frame.

- **The calibration crashed on your real data** (`center_mean` saw 3-D "channels"). Root cause: the
  flat-field step passed the per-channel black level (4 values) to `load_rggb_planes`, which
  subtracts one black level from the whole mosaic before splitting it, so NumPy broadcast the
  mosaic into four copies. My unit tests covered each calibration function, but none ran
  `run_calibration` itself with a per-channel black level, which is the only place the two met.
  Fixed at the cause (per-channel conversion on DN planes), guarded (`mosaic_to_rggb_planes` now
  refuses a per-channel black level), and covered by an end-to-end test of `run_calibration`
  on fake dark and flat frames. Writing that test exposed a second latent problem: the
  `calibration/` path was bound at import time, so nothing could redirect it.

- **My hot-pixel threshold was statistically right and practically wrong.** "6 robust sd" was
  measured on 12-frame means, whose spread is a fraction of one frame's noise, so it flagged
  6465 pixels that no photograph would show (max 26 DN above black). Found when you asked
  whether there really were that many: reading `excess_dn` against the read noise. Fixed with a
  second, physical test (visible in one frame).
- **A test depended on the repository's state.** The Part A end-to-end test read the committed
  `calibration/`; once you committed real calibration it applied your real shading map to
  synthetic data. It now uses an empty calibration folder.
- **A claim of mine that was too strong (R13).** I first wrote that frame 0's 1.3% brightness
  drift would bias the noise fit "like x²". The test disagreed: the binned fit measures spread
  about each bin's median, which removes most of a brightness offset. The drift only widens the
  spread inside a bin, which matters when few blocks force wide bins. The docstring now says that.
- **The noise model was fitted on a resampled frame (R1).** Part B fitted on the last frame
  after alignment had resampled it, which quiets the noise; K read 21% low on the sample (1.95 vs.
  2.47), and the scored frames 0–3 carried the same quieter, correlated noise. Found by comparing
  Part B's K with `--noise-iso`'s frame-0 value. A first fix (move the truth onto every frame,
  including the fit frame) overshot on frames with larger shifts: blurring the truth's scene
  leaves edges in the difference. Fitting on frame 0, which needs no resampling at all, agrees
  with `--noise-iso` (2.47 vs. 2.45).
- **Found by the theory review (R2, R5).** The clean-input column ran NLM on a 19-frame mean
  with the single-frame noise model, so it measured over-smoothing, not the stage. The
  black-level ± came from a formula for continuous, independent pixels applied to 12-frame
  means quantized to 1/12 DN. Neither changes an ablation cost; both change what a number says.

- **My patch moved your Q17 answer under Q19.** Patch 0009 inserted Q18 and Q19 right after the
  `_Answer:_` marker of Q17, in the middle of its line, so your answer text was pushed below
  them. My edit helper matched a string, not a whole line. You caught it; Q17 is restored.
  From now on, new tracker text goes only after complete lines.
- **My table checker hid a broken row.** A `|` inside a cell's text split a Part B row; the
  aligner padded every row to the new width, so the "ragged table" check passed. Caught by
  reading the row; the check now also flags tables with blank header columns.
- **A training test asked too much of 120 tiny steps** (2% better than the input, not 20%).
  Measured what a short run reliably does (300 steps: 0.45×) and set the test from that.

- **LPIPS crashed on your machine, never on mine.** My sandbox can't download AlexNet's
  weights, so LPIPS took its "not measured" fallback here and that code path never ran in my
  tests. On your Mac the weights downloaded, and the end-to-end test's ~29 px tiles died
  inside AlexNet, which needs 31 px. Fixed with a minimum-size LPIPS grid. The end-to-end test
  now uses a stand-in LPIPS with AlexNet's limit, so the path runs everywhere; that test fails
  on the old code with your error and passes on the new.

- **A finished training run died at the printout.** `report.table` raised on a 111-character
  Part B table (the per-ISO detail verdicts made it wide), after the model had trained. Nothing
  was lost: the model and score CSVs are written before printing, and rerunning loads the model.
  Fixed twice over: tables never raise, and the verdicts moved to their own line. The Part A and
  Part B end-to-end tests now fail on any over-wide table, so it shows up in seconds, not after
  a training run.

- **My Part B read-noise uncertainty dropped a term Project 1 had.** I propagated
  r = sqrt(b) / a as if a and b were independent, but a fitted slope and intercept are
  correlated, and Project 1 includes the covariance. Caught by your question. Now one helper
  uses P1's formula, and a Monte Carlo test shows the old form was off by more than 15%.

- **Two of my Part C test expectations were wrong, not the code.** The greedy-matching test
  expected 0 matches where greedy order correctly gives 1. The end-to-end test's synthetic
  scene gave each Bayer plane its own random texture, so its "colors" shared no edges and the
  orientation correlation was low (0.4). The right turn was still found. Fixed the tests: a
  case where greedy order changes the count, and one neutral scene seen by all four channels
  (correlation > 0.9).
- **My table aligner would have re-padded every table you edited** (190 changed lines of
  whitespace). Reverted; tracker edits now only check tables, never reformat them.

- **My first N2N targets were brightness-matched with a biased estimator.** I reused
  `frame_gains`, which fits least squares against its reference. Against one noisy frame that
  is biased low (regression dilution, ~0.5% at ISO 2000), which would brighten every target. My
  own drift test caught it (an offset of 9 standard errors). Fixed with a ratio of sums
  (`pair_gains`), with a test showing both estimators against the analytic dilution.
- **Avoided a repeat of the "test reads the repository" failure:** the existing Part B
  end-to-end test now points `--n2n-model` at a temporary path, so committing
  `models/dncnn_n2n.pt` won't change what it checks.

- **Part C squashed my images instead of cropping them.** The phone JPEGs are 16:9 center crops
  of the 4:3 raw frame. My orientation matcher only allowed aspect ratios within 10%, so it
  rejected every turn and the images were resized into 16:9. My end-to-end test wrote a 4:3
  "phone JPEG", so it couldn't catch this. The run did print a warning on every scene, but I
  missed it: my first sample run's output was cut off, the rerun was cached, and when I looked at
  the detection figure I didn't notice that all three panels were 16:9. Found in the Dec 3 tracker
  check, reading the full-data log line by line. Fixed (Dec 4) with a crop search; the new tests
  use 16:9 and zoomed JPEGs, and one checks that a square stays square.

- **Part C's cache could lose detections.** The detections file was rewritten only when a scene
  was computed, while the scene list was rewritten at the end of every run. A run that computed
  some scenes and reused others left a detections file holding only the computed ones, and the
  next fully cached run trusted it: the committed 19-scene log counts 28 phone detections where
  there are 99 (only `APC_0689` and `APC_0690`, 12 + 16, were left in the file). Caught by
  comparing that log with `misc/results2_without_0836.json`, which a correct run wrote. Fixed: both
  files are written in full at the end of every run, and a cached scene is reused only if the file
  holds as many of its detections as were recorded. A regression test empties the file and checks
  that the scene is recomputed and the summary is unchanged; it fails on the old code.

### AI tools used

- Claude Opus 5.5 (Anthropic): code, tests, docstrings and this tracker, delivered as patches that
  were reviewed and run locally before each commit.
- How it was checked: the test suite (analytic and known-good comparisons above), local runs on
  the real data, and reading the printed numbers against expectations (√N, sign of the
  MHC − bilinear difference).

### Still unsure

- `APC_0857` ("jpg zoomed"): the alignment searches zooms up to about 3× and reports the zoom it
  finds; check its correlation in the Part C log after the rerun.

- How much of N2N's lead is the noise model and how much is scene match (N2N trained on the
  test scene's texture). The README's "What I would do next" gives the two checks that would
  tell; not run, by choice. Since the Fourier rerun the lead grows with ISO (+0.68 → +0.90 dB),
  which leans toward the noise model; the bilinear run had shown the opposite.
- Why the supervised DnCNN scores 0.3–0.5 dB *below* the noisy frame in raw PSNR at ISO 200 and
  above while winning by ~1 dB in display PSNR. One reading: it wins in the shadows (which the
  tone curve stretches) and adds a small error in the bright regions. Error by brightness bin
  would tell; written up as a README next step, not run (Part B ⏸ row).

- ~~Why MHC only ties bilinear on the full frame~~ Answered (R3): co-siting R and B flips the
  full frame too, −0.08 → +1.03 ± 0.05 dB.
- Whether `estimate_noise_model` is biased by Lightroom's spatially correlated noise. The ISO 64
  check against P1 will tell (Q4).
- Why NLM helps so little on the real crop. Is it the scene (grass and needles textured at the
  noise scale, so few similar patches), or something in Lightroom's raw processing? A smoother
  scene (a detector frame) would tell.
- How much of the neighbor correlation (0.03–0.14) is the sensor and how much scene leftovers
  in the burst difference. **Answered by the flat pairs (ISO 200, no scene, no resampling):**
  horizontal and vertical neighbors +0.001 / +0.002, diagonal +0.101, same color two pixels
  apart −0.021 / −0.027. The row/column correlation in the bursts was scene leftovers; the
  diagonal one is real. Still open: what causes it (Lightroom's raw processing, sensor
  crosstalk, or the 48 MP quad-Bayer sensor binning to the 12 MP raw).
- Burst-fitted K is good to about ±20%: at ISO 200 the flat-field PTC gives 0.790 and the burst
  fits 0.93–1.04 (scene leftovers), and per-frame K on the sample spreads 2.3–3.5 when the
  truth is moved onto frames shifted by up to 0.1 px. The flat-field value is the anchor.
- The read-noise term is negative only on the committed crop (−7.5e−7 ± 2.6e−7). On the full
  frame it is 7.35e−7 ± 4.9e−8 (1.40 e⁻), and √b matches the dark frames within 12%, so the crop
  simply has too few dark pixels to resolve it.
- Is defect correction already done before the DNG is written? No dark pixel is more than 26 DN
  above black even at ISO 2000 and 1/10 s, and the flats have no dead or bright pixel. That is
  what upstream correction (Apple's capture pipeline or Lightroom) would look like; it can't be
  proven from these files. The weak "warm" tail is real: 490 pixels are elevated at both ISOs,
  red over-represented at both.
- The lens-shading map falls to 0.21 at the corners in every channel (Q19). A non-uniform flat
  target or light source would look the same as lens falloff. A GainMap in the DNG, if present,
  would settle it (R6).
- Whether white synthetic noise is good enough for training when the real raw noise is
  correlated between neighbors (R1). Partly answered: good enough to beat NLM by ~1 dB at every
  ISO, but N2N on real frames beats it by another 0.7–0.9 dB.
- ~~LPIPS tile size~~ The full run scores LPIPS on tiles of at least 64 px (`lpips_slices`).
- Whether 6×8 tiles are independent enough for the standard error. Neighboring tiles share edge
  content, so the uncertainty may be slightly low.

---

## Talking points (fill in as numbers arrive)

- **Noise2Noise (ambition):** a denoiser trained with no clean images at all, only pairs of real
  noisy frames, compared with one trained on synthetic noise from the measured model.
  - **Full data (Dec 5, Fourier alignment):** N2N beats the supervised DnCNN at every ISO,
    +0.68 ± 0.04 dB (ISO 64) rising to +0.90 ± 0.04 dB (ISO 2000), on windows disjoint from the
    test crop; better SSIM everywhere, LPIPS tied at ISO 64 and 80. (The sample's +1.53 dB
    trained on the test scene and isn't reportable. The first full run's +0.71 to +3.00 dB was
    against a bilinear-blurred truth, R17.)
  - **Explanation 1, the noise model:** the real noise is correlated (R1), and the white
    Poisson-Gaussian training noise doesn't contain that; N2N learns an _implicit_ noise model
    from real frames. The lecture's "noise it has never seen" lesson.
  - **Sign check (corrected Dec 6):** the flat-field pairs, which have no scene and no
    resampling, show horizontal and vertical neighbors uncorrelated (+0.001, +0.002), diagonal
    neighbors (G1–G2, R–B) at +0.10, and same-color neighbors two pixels apart slightly
    _anticorrelated_ (−0.02 to −0.03). The earlier "smoothing, not sharpening" reading came from
    burst differences, where scene leftovers add positive row/column correlation. The faint
    same-color anticorrelation is the signature of a mild sharpening; the diagonal term could be
    processing or sensor crosstalk. Either way the noise is not white.
  - **Explanation 2, scene match:** N2N trained on the same lawn as the test crop; the supervised
    network on unrelated scenes. A scene-match advantage should show most where noise matters
    least (low ISO). Since the Fourier rerun the margins do the opposite: smallest at ISO 64
    (+0.68 dB), largest at ISO 2000 (+0.90 dB), which leans toward explanation 1. The bilinear
    run had shown the scene-match pattern, partly because bilinear shifts smoothed the truths.
  - **What I would do next** (README section of that name): (1) supervised training on the same
    windows as N2N, to isolate the noise model; (2) neighbor correlation of each method's error;
    (3) error by brightness bin, for the supervised DnCNN's raw-PSNR loss to the noisy frame.
    Written up as future work, not run (Dec 3 decision: move to verification and the write-up).
  - Its training loss sits higher than the supervised one by design: a noisy target's own
    variance can't be learned away.
- **Part C on the committed frame** (my sandbox: 2-core Xeon, CPU only, stand-in detector):
  - ONNX matches PyTorch to 2.4e-7, the size of float32's own rounding (1.6e-7).
  - The learned stage takes 2.5 s on a 12 MP frame on the CPU.
  - The whole pipeline takes 8.6 s, denoising 50% and demosaicing 32%. The phone takes a few ms
    on fixed-function ISP hardware: roughly a thousandfold gap, mostly NumPy and Python doing
    per-pixel work one stage at a time, with every stage writing a full 12 MP float image to memory.
  - Your Mac's MPS numbers replace these. **Full (Apple M1):** learned stage 1117 ± 27 ms on the
    CPU, 191 ± 3 ms on MPS; whole pipeline 2.71 ± 0.22 s per 12 MP frame, demosaicing 49%.
- **Part C detector (full, 19 scenes, after the crop fix):** my ISP agrees with the phone JPEG at
  0.72 ± 0.06, raw minimal at 0.47 ± 0.09; detections 99 / 79 / 46. No single display stage
  (sharpening, tone curve, color matrix, denoising) moves agreement or labels found beyond 2 se:
  what the detector needs is a properly exposed, white-balanced, demosaiced image, not a pretty
  one.
- **Training overlap in Part C (`APC_0836`):** `APC_0836` (ISO 64, shade) was one of the 19
  low-ISO frames the supervised DnCNN trained on, and it shows a different part of the same yard
  as the still life the Noise2Noise network trained on, so in Part C both networks would have been
  denoising a scene whose content they had already seen. It was also the only scene where my
  pipeline found far more objects than the phone's JPEG (10 detections against 3, none in the
  minimal raw version), while on every other scene mine found at most one more than the phone,
  though the numbers can't say whether the overlap caused that. Removing it and rerunning Part C on
  19 scenes moved my ISP's agreement with the phone from 0.710 ± 0.057 to 0.723 ± 0.058 and its
  mean confidence from 0.822 ± 0.025 to 0.837 ± 0.025, small next to the uncertainties, so one
  overlapping scene did not change the conclusions.
  (Numbers from `misc/results2_with_0836.json` and `misc/results2_without_0836.json`. The Dec 5
  rerun after the cache fix gives the same agreement, 0.723 ± 0.058. Its mean confidence, 0.851 ±
  0.025, uses the R16 estimator (mean of per-scene means), so it isn't comparable with the 0.822
  and 0.837 above.)
- **Part C limitation to state:** `APC_0857` is noted "jpg zoomed". Its JPEG frames the scene
  differently, so box agreement is penalized there regardless of the ISP. The per-scene table
  (`partC_per_scene.csv`) shows it; report it rather than drop it silently.

- **Part 0 (ISO 2000, 20 frames, 2011 × 1507 reference):** against the averaged reference,
  bilinear 40.46 ± 0.71 dB and MHC 40.38 ± 0.68 dB (Dec 5 Fourier rerun, 4 more px cut: 39.84 ±
  0.71 and 39.77 ± 0.69; the differences below are unchanged); MHC − bilinear = −0.08 ± 0.05 dB (paired),
  noise share 1%. Against frame 0 alone: −0.30 ± 0.05 dB, noise share 20–26%. Averaging moved the
  difference 0.22 dB toward MHC, the direction the assignment predicts, but did not flip its sign.
  This is the [[Ground truth]] lesson: a noisy reference penalizes the method that amplifies
  noise. The surprise is that with noise removed MHC still only ties.
  Candidate reasons, to check:
  - The 2×2 reference samples R, G and B half a pixel apart, which weakens the high-frequency
    correlation between channels that MHC's correction relies on. **Confirmed on the sample (R3):**
    co-siting R and B moves MHC − bilinear from +0.11 to +0.99 dB.
  - [[Lightroom raw processing]] already sharpened the mosaic.
  - The saturated apple and fungus break the color-correlation assumption.
- **Part 0 on the committed crop vs. the full frame:** on the 512 × 512 crop, MHC − bilinear =
  +0.11 ± 0.07 dB (averaged reference). On the full frame it was −0.08 ± 0.05 dB. The crop is
  the most detailed unclipped window, so the sign of the MHC advantage depends on scene
  content. That's what the [[Scene-sampling uncertainty]] measures, and why the reported
  numbers come from `--data full`.
- **Part A on the committed crop (ISO 2000; shading and defects not yet calibrated):**
  - Skipping the black level costs 18.5 ± 0.1 dB, against the 0.08 dB that separates bilinear
    from MHC in Part 0. Lecture 7's claim holds on this camera.
  - Sharpening first costs 0.69 ± 0.04 dB. The unsharp mask passes constants unchanged, so
    "before black level" equals "right after it": the cost is from sharpening raw noise before
    denoising. One clue to what Lightroom's raw pre-processing could be doing.
  - Swapping WB and demosaicing costs 5.9 ± 0.1 dB; with clean input it still scores only 23.9 dB.
    The visible effect is cyan/magenta fringes on the grass blades.
  - Surprises: removing sharpening _raises_ PSNR by 1.1 dB (sharpening amplifies the frame's
    leftover noise), and NLM is worth only +0.13 dB on this texture.
  - Full-resolution run on `APC_0689`: 8.7 s, denoising 62%, demosaicing 25% (Part C's "which
    stage dominates").
- **Part A on the full frame (ISO 2000, 20 frames; first calibration):** baseline 26.49 ± 0.19 dB.
  - Skipping the black level costs 19.69 ± 0.15 dB, and moving it after shading and defects
    17.83 ± 0.60 dB, against 2.22 ± 0.15 dB for bilinear instead of MHC (itself inflated by an
    MHC-made truth; Part 0's unbiased difference is 0.08 dB). Lecture 7's claim holds.
  - Lens shading removed: 9.92 ± 0.52 dB, the second-largest cost (pending Q19).
  - WB swapped: 3.16 ± 0.13 dB; sharpening first: 0.75 ± 0.04 dB.
  - NLM is worth 1.89 ± 0.17 dB on the full frame, against 0.13 dB on the grass-only crop: it
    helps where there are smooth regions with repeated structure.
  - Sharpening removed: −1.40 ± 0.04 dB (it amplifies the frame's leftover noise).
  - Defect correction: +0.01 dB, consistent with almost no visible hot pixels.
- **Part A on the full frame, Dec 5 rerun (Fourier alignment, per-ISO defects):** baseline
  26.43 ± 0.19 dB; black level after shading and defects +17.79 ± 0.59, removed +19.66 ± 0.14;
  lens shading removed +9.81 ± 0.51; WB swapped +3.01 ± 0.13; bilinear +2.51 ± 0.16; NLM removed
  +1.80 ± 0.16; sharpen first +0.63 ± 0.03; defects +0.00; sharpening removed −0.96 ± 0.04 (still
  better without it, so it isn't the bilinear-truth artifact of R17). Truth ceiling 37.99 ±
  0.23 dB, far above every row.
- **Part B on the committed crop (ISO 2000, 400 demo steps on one clean scene):** DnCNN −
  NLM = **+0.79 ± 0.10 dB** in display PSNR (30.83 vs. 30.04), SSIM 0.939 vs. 0.925; in raw
  PSNR only +0.06 dB. The sRGB tone curve stretches the dark regions, where the denoisers
  differ most, so the display score weights them more. No fabricated or erased detail by the
  high-pass test.
- **Data discipline:** the repository holds a 512 × 512 × 16 crop (8 MB) and one raw/JPEG
  pair. The full capture set is several GB. The one command runs on the sample; the reported
  numbers come from `--data full`. That's the professional habit: separate data from code, and
  make the code reproducible on a small, representative slice.
- **Part 0 noise check:** single-frame / averaged noise = 5.29, against √20 = 4.47. Frame 0 is
  unwarped, while the other frames' sub-pixel warps smooth their noise a little, which raises the
  ratio. Its std is above its MAD (5.2 × 10⁻³ vs 3.9 × 10⁻³), so frame 0's difference also has
  heavy tails: edges, or [[Hot pixels]].
- Ablation: cost of skipping black level vs. the bilinear→MHC gain, in dB, on this camera.
- Why WB precedes demosaic: MHC's gradient correction mixes channels, so unbalanced channels leak
  color into edges.
- Lightroom's raw processing (or the sensor) makes the raw noise spatially correlated (diagonal
  +0.10, same-color lag-2 −0.02 to −0.03 on flat pairs), which the synthetic Poisson-Gaussian
  training noise does not model: the likely reason N2N on real frames beats the supervised
  DnCNN by 0.7–0.9 dB.
- Phone vs. mine: milliseconds on a dedicated ISP vs. seconds in Python; the dominant stage.
- NLM strength: h = 1 "did almost nothing" because OpenCV weights a patch by exp(−d²/(h²·C)),
  and two pure-noise 4-channel patches already differ by d ≈ 4.5 noise sd. That gives a weight of
  0.006 at h = 1 and 0.28 at h = 2.
- **The 2×2 reference itself held MHC back (R3, sample crop).** R and B are sampled half a
  reference pixel apart, so every edge has a color step MHC's correction assumes away. Moving R
  and B to the block center with a Fourier shift turns MHC − bilinear from +0.11 to +0.99 dB. A
  ground truth can be noise-free and still biased: it has to be built the way the method assumes
  the world is, or the bias has to be stated.
- **The truth is good enough (R4):** its own noise caps any PSNR at 40.7 dB on the sample, far
  above the 27.6 dB baseline, so the ablation measures the pipeline, not the reference.
- **Is the raw really raw? (R1, sample crop)** The scene-free difference between two frames is
  correlated between neighbors (0.07 along rows, 0.11 diagonally), and K computed from 8 × 8
  block averages is 35% higher than per pixel. Something smooths the mosaic before the DNG is
  written, so a per-pixel noise model underestimates K, and so would a denoiser trained on
  white Poisson-Gaussian noise. The block-average trick recovers the sensor's value because a
  smoothing filter that keeps flat areas flat can't change the noise power at zero frequency.
- **ISO is not all gain (R1).** The sensor's analog gain stops at about ISO 430: from ISO 1000 to
  2000, K stays at 1.8 DN/e⁻ and the camera's own NoiseProfile agrees. The rest of the ISO is a
  DNG BaselineExposure of 1.21 and 2.21 EV, applied by the raw converter to the picture, never
  to the DN; ISO / 2^BE is 432 at both. A raw-domain denoiser has to be told the raw noise, not
  the ISO.
- **Measuring noise on aligned frames (R1).** A bilinear sub-pixel shift averages neighbors, so
  it quiets the noise: K fitted on a resampled frame read 21% low on the sample. Fit on the one
  frame alignment never touches, and move the low-noise reference instead of the noisy frame.
- **A reference can be noise-free and still biased (R17).** A bilinear sub-pixel shift blurs the
  scene as well as the noise, so a truth built from bilinear-aligned frames is slightly soft and
  rewards methods that smooth: removing sharpening looked 1.1 dB *better* in Part A, and a
  Noise2Noise network learned to copy the blur. An exact Fourier shift (all-pass) removes it:
  the noisy frame's error against that truth matches the noise model within 2%.
- **Measure what the fit can't see (R14).** The read noise is the noise model's intercept: on a
  lit scene it is 1% of the darkest bin's variance, so a straight-line fit extrapolates it into
  noise and sometimes below zero. Dark frames at every ISO measure it directly; the burst then
  only has to give the slope. One recipe at every ISO, and no NaN in any reported number.
- Machine vs. person: which display stages ([[Tone curve]], [[Unsharp masking]]) move detector
  confidence. Answered: none beyond its uncertainty (see the Part C detector point).

---

## Done log

- HW5: CFA handling, 2×2 ground truth, bilinear and MHC from scratch, noise-gain analysis of both
  kernels, crop figures. Tests in `tests/test_demosaic.py`.
- HW6: PyTorch basics, receptive field, `SmallDnCNN`.
- HW7: burst load/align/average with cross-checks, supervised and Noise2Noise training, correlated
  noise and real-frame failure cases, ONNX export and CPU timing. Tests in `test_burst.py`,
  `test_denoiser.py`, `test_onnx_export.py`.
- Project 2 (this branch): `project2.py` skeleton; Part 0 (averaged-burst demosaicing reference,
  PSNR/SSIM with uncertainty, half-split residual noise, single-frame comparison, cache);
  `results2.json` writer. Tests in `test_part0.py`, `test_results.py`.
- Part 0 run on `set3_ISO2000` (log: `misc/project2_output.txt`). Code tidy-up: every import at
  the top of its module (the torch/ONNX tests keep theirs right after `pytest.importorskip`, and
  `onnx_export.py` keeps its module-level `try` for the optional ONNX packages). The assignment
  is credited wherever its text is quoted: `project2.py`, `burst.py`, `metrics.py`,
  `test_part0.py`, and the HW5–HW7 script headers.
- Sample-data workflow per Prof. McNames' data notes: `my_library/sample_data.py` (RGGB-phase
  crop in raw DN, `.npy` + `.json` sidecar, capture inventory), `make_sample_data.py`, and
  `project2.py --data sample|full` (sample is the default; only full writes `results2.json`).
  Tests cover crop phase for all four CFA layouts, the crop/full-frame correspondence, the DN
  round trip, crop selection on fake raw files, and the default run leaving `results2.json`
  untouched.
- Sample data committed (`APC_0689` DNG/JPG + 16-frame crop, 21.3 MB). Output hygiene: every
  part prints whether it ran on the committed sample or the full set, printed paths go through
  `report.rel`, and the Part 0 noise lines state units (std, fraction of full scale, DN). Pandas
  tables as CSV: capture inventory, `misc/detector_scenes.csv` (merge-safe), Part 0 scores and
  per-frame shifts. Tests in `test_sample_data.py`.
- macOS case-insensitive JPEG lookup fixed (`sample_data.find_jpeg`). `my_library/coco.py`: the
  torchvision 1–90 COCO list (checked against torchvision) and a label validator, run by
  `make_sample_data.py --tables-only`. Added the "Decisions and verification" section.
- Part A: `my_library/isp.py` (stages, VST + NLM, runner, ablations), `my_library/calibration.py`
  (dark frames, defects, shading, PTC, WB and CCM tables), `my_library/isp_figures.py`,
  `project2.py --calibrate` and Part A, `calibration/p1_white_balance_gains.csv`. 26 tests in
  `test_isp.py` and `test_calibration.py`. Run on the committed sample; full run pending.
- Fixed the calibration crash on real data (per-channel black level broadcast in the flat-field
  step); `center_mean` takes any `(..., h, w)`; `mosaic_to_rggb_planes` refuses a per-channel
  black level; `calibration/` resolved at call time; end-to-end calibration test.
- Hot pixels need to be visible in one frame (else "warm", recorded only); defects chosen per
  ISO; `run_pipeline` uses `match`/`case` with guards; the clean-input column shows "identical"
  instead of `inf`; the Part A end-to-end test no longer reads the committed calibration.
- Part B: `my_library/learned.py` (stabilized domain, synthetic pairs, training, real test pairs,
  LPIPS per tile, detail verdict, failure-crop search), `project2.run_part_b` and its options
  (`--model`, `--retrain`, `--train-steps`, `--train-isos`), `burst.aligned_frames`,
  `SmallDnCNN(c_io)`, `train_denoiser(sampler)`, a `denoiser` hook in `isp.run_pipeline`.
  12 tests in `test_learned.py`. Run on the committed sample.
- Printouts never fatal (`report.table` notes width on stderr); Part B verdicts on their own line;
  width checks in the end-to-end tests.
- `burst.electrons_from_model` (K and read noise with P1's covariance-aware propagation); Part B
  runtime (per-call time, patches/s, progress time apart, peak memory; `partB_runtime.csv`);
  `detail_verdict` without the unused `noisy`; offline LPIPS tried once.
- Theory review of `project2.py`, `calibration.py` and `isp.py` (Nov 30): algorithms and core math
  correct; open findings R1–R12 under TODO, new rows under Verification.
- R1 tests (`my_library/noise_iso.py`, `project2.py --noise-iso`, `tests/test_noise_iso.py`):
  neighbor correlation of the scene-free difference, K from block means, K vs. ISO with the DNG
  NoiseProfile and BaselineExposure. Frame 0 is brightness-matched before every noise fit,
  Part A's included (R13). `part0_source`'s full-data branch became `burst_source` (also used
  by the sweep, on central crops). P1's K and read noise are named constants; the Part A line
  no longer implies K ∝ ISO.
- Review R2–R5: clean-input runs use the leave-one-out mean's own noise (R2); Part 0 adds the
  co-sited and 2×2-box references (`burst.cosite_reference`, R3); Part A reports the truth's
  residual noise and PSNR ceiling (`project2.truth_noise`, R4); black level is the mean of
  per-pixel means with SE from the frame means (R5). Tests in `test_part0.py`, `test_isp.py`,
  `test_calibration.py`.
- R1 closed: analog gain stops near ISO 430, the rest is BaselineExposure (`--noise-iso` now
  prints analog ISO and K scaled from the flat-field PTC, and runs the whiteness test on the
  flat pairs). Part B fits the noise model on frame 0 and scores frames 1–4 as loaded with the
  truth moved onto them (`--shift-truth`, default; `--no-shift-truth` for the old way).
- R14: read-noise floor from dark frames at every burst ISO (64, 80, 200, 1000, 2000), slope
  fitted with b fixed (Part A, Part B), read-noise SE from the frames, ISO 200 cross-check
  against the photon-transfer intercept.
- Part C: `my_library/detector.py` (Faster R-CNN wrapper, orientation, IoU matching, agreement,
  labels found), HW7's ONNX helpers generalized to C channels plus GPU timing (`ox.time_torch`),
  `project2.run_part_c` (learned-stage latency, per-scene pipeline versions and stage times,
  detections saved per scene, summary and stage effects, LaTeX, figure, results), shared
  `scene_calibration`. 15 tests in `test_detector.py`. Run on the committed frame.
- Noise2Noise (ambition): `learned.n2n_pairs`, `pair_gains`, `make_pair_sampler`, `train(sampler=)`;
  `project2.n2n_sources`, `train_n2n`, N2N rows in Part B's tables, `burst_source(at=)`; `--n2n`,
  `--n2n-model`. 6 tests in `test_learned.py`. Run on the committed sample.
- Noise2Noise full-data results recorded; README "What I would do next" (scene-match control,
  error-correlation check); correlation-sign correction (smoothing, not sharpening).
- Part C JPEG alignment fixed: `det.find_alignment` (turn, width ratio, offset; refined to the pixel)
  and cropping `to_reference_frame`; per-scene `jpeg_scale`, `jpeg_x0`, `jpeg_y0`, `alignment` in
  `partC_scenes.csv`; stale cache entries recompute. 5 new tests.
- `APC_0836` talking point and decision; Part C detections-cache fix (count check, both files
  written in full every run) with a regression test.
- Review of Part C and Noise2Noise (Dec 3): squashed JPEG match (fixed earlier); R15 N2N bias
  derivation corrected in the docstring, `lrn.n2n_target_bias` with a simulation test; R16 mean
  confidence as the mean of per-scene means, read as conditional; R17 bilinear-truth blur
  recorded as open (sample numbers, fix described).
- R17 fixed in code: Fourier (all-pass) alignment and truth shifts behind `--align` (default
  fourier) in Parts 0, A, B, N2N and `--noise-iso`; caches and the N2N model record the method;
  two tests; sample effects recorded in the R17 row.
- Part C detection figures cover every scene: `project2.detection_pages` writes 3 scenes per page
  (page 1 keeps the name `partC_detections.png`, then `_2`, `_3`, …), all boxes drawn (no
  12-box cap), stale pages from an earlier run deleted; a missing image says so. One test.
- Tracker updated with the Dec 5 full run (Dec 6): R17 closed; Part B, Part C and ambition rows
  carry the new numbers; N2N's lead now grows with ISO; noise-correlation sign check corrected
  from the flat pairs; DnCNN parameter count corrected to 39,332; "Still unsure" items answered
  or narrowed.
- Raw-PSNR unknown written up as a next step (Dec 6): README "What I would do next" gains a
  "Where does the supervised network lose in raw PSNR?" subsection (error by brightness bin);
  Part B ⏸ row, talking point and "Still unsure" point to it. Not implemented. README, results2
  and capture-description rows brought up to date; figures row flags that `Figures/` is empty.
- Verification: the assignment's two example tests (constant image reproduced exactly; idempotent
  where it should be) checked off against the suite (Dec 6). Constant-image demosaicing and the
  unsharp-mask constant test added to the table (defect idempotence and uniform gray were already
  there); README "How the work was checked" lists them with two gaps (no flat-input test for NLM;
  the pipeline's demosaic test checks the interior only).
