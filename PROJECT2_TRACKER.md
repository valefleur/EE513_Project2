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
   dark frames at ISO 64 and 2000. Still to do: pick 10–20 detector scenes (Q15).
2. ✅ `project2.py` skeleton and **Part 0**: [[Demosaicing]] rescored against the
   [[Burst averaging|averaged burst]], run on `set3_ISO2000` (numbers under Talking points).
   ✅ **Committed sample data** (Prof. McNames' data notes, below): `sample_data/` (21.3 MB)
   is committed, and the one command runs on it. Every part's output says which data it used.
3. ⬜ Part A pipeline as a chain of stage functions, reusing HW4/HW5 code; [[Ablation study|ablation]] table.
4. ⬜ Part B: reuse the HW7 [[DnCNN]] and training loop; switch training noise to the
   [[Poisson-Gaussian noise model]] fitted per burst ISO (Q4); evaluate on real burst pairs vs.
   the classical denoiser.
5. ⬜ Part C: reuse `onnx_export.py` for latency; time the whole pipeline; run the [[Object detection|detector]].
6. ⬜ Report (3–5 pp), statement (1 p), README, video, PDF.

---

## Photo shoots

| #   | Capture                | Requirement                                                                                                                            | Status | Notes                                                                                                                                                                   |
| :-- | :--------------------- | :------------------------------------------------------------------------------------------------------------------------------------- | :----- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1a  | Burst, high ISO        | ≥ 16 raw frames, tripod, static scene, visibly noisy                                                                                   | ✅     | `Project2/Still-Life/stable/set3_ISO2000` (HW7)                                                                                                                         |
| 1b  | Bursts, low / mid ISO  | Same scene, more ISO settings across the range                                                                                         | ✅     | 20–25 frames each: `set5_ISO64`, `set4_ISO80`, `set1_ISO200`, `set2_ISO1000`, `set3_ISO2000` (Q2, Q12)                                                                  |
| 1c  | Burst, drifting        | Not required: a burst whose frames move                                                                                                | ✅     | `Project2/Still-Life/unstable/`: tripod sinking into mud, > 1 px drift over the set. Alignment stress test, and the [[Noise2Noise]] pairs if needed                     |
| 2   | Detail scene           | 1 raw at base ISO, fine high-contrast detail + a strongly saturated color                                                              | ✅     | Any frame of the ISO 64 still-life burst: grass, pine needles, pine cones, leaves, a **red apple**, **orange fungus** (Q6)                                              |
| 3   | Detector scenes        | 10–20 scenes, raw **and** phone JPEG from one press; people, cars, chairs, bottles, cups, laptops, dogs; some dim / backlit / high ISO | ✅     | ~35 DNG + JPG pairs (same file stem) in `Project2/Detector_Scenes/`, varied lighting, ISO, shutter and on-camera WB (Q11, Q13). Choosing 10–20 is Q15                   |
| 4   | Dark frames            | Lens-capped frames for the [[Hot pixels\|hot/stuck pixel]] map                                                                         | ✅     | `Project2/Dark_Frames/ISO2000/` and `ISO64/`, current Lightroom profile                                                                                                 |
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

## TODO

### Infrastructure

| Status | Label | Task                                                                                                                                                                                                                   | Reuse                                                                                                                                      |
| :----- | :---- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------- |
| 🟡     | [req] | `project2.py`: one command, `--part0/--part-a/--part-b/--part-c`, constants at top                                                                                                                                     | Layout of P1 `project1.py`. Skeleton and Part 0 done; A–C are placeholders                                                                 |
| ✅     | [req] | `results2.json` writer validated against `misc/results2.template.json`; `[value, uncertainty]` pairs, `null` if not measured                                                                                           | P1 `my_library/results.py`, ported; `tests/test_results.py`                                                                                |
| 🟡     | [req] | Persist P1 calibration once (black, saturation, per-channel shading, WB gains, CCM) so P2 never recomputes it                                                                                                          | CCMs already in `misc/color_matrices.json`; gains from `misc/hw4_output.txt` (05a); shading still to export from P1                        |
| ✅     | [req] | Committed sample data, and the one command runs on it: `--data sample` (default) reads `sample_data/` and writes to `output/project2/sample/`; `--data full` writes `results2.json`. Every part prints its data source | `my_library/sample_data.py`, `make_sample_data.py`; `sample_data/` = 16-frame crop + `APC_0689` DNG/JPG, 21.3 MB                           |
| 🟡     | [req] | README capture-set description: camera, lens, ISO, shutter, frame counts, subject                                                                                                                                      | Table generated (`output/project2/capture_inventory.md`, also `.csv`); fill in "What it shows" and paste it under README "The capture set" |
| ✅     | [opt] | Printed paths are relative (no home directory in committed logs); tables stored with pandas as CSV                                                                                                                     | `report.rel`; Part 0 writes `part0_scores.csv`, `part0_frame_shifts.csv`; `tests/test_sample_data.py`                                      |
| ⬜     | [req] | Commit the figures (`output/` is ignored and lives on Google Drive) and the ONNX model if < 50 MB                                                                                                                      | Copy the report's figures into a committed `figures/` folder                                                                               |
| ⬜     | [req] | Repository under 100 MB at submission                                                                                                                                                                                  | Check with `du -sh .git` (1.5 MB now)                                                                                                      |
| 🟡     | [req] | LaTeX tables to `.txt` under `output/project2/<part>/`                                                                                                                                                                 | `my_library/latex_formatter.py`; Part 0 writes `part0_demosaic_psnr_ssim.txt`                                                              |
| ⬜     | [req] | README: problem, method, results table, one-command reproduction (`uv sync --group learning`, `uv run python project2.py`)                                                                                             | P1 README structure                                                                                                                        |
| ✅     | [req] | Commit history over four weeks                                                                                                                                                                                         | HW5–HW7 branches already show it                                                                                                           |
| ✅     | [opt] | [[Scene-sampling uncertainty]] for single-image metrics: tile standard error, paired difference                                                                                                                        | New `my_library/metrics.py`, tested against analytic results                                                                               |

### Part 0: demosaicing rescored on the averaged burst (Q10)

| Status | Label | Task                                                                                                                                                                                                                                              | Reuse                                                                                                                    |
| :----- | :---- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------- |
| ✅     | [req] | Four [[Bayer CFA]] planes loaded per frame, aligned on G1 by [[Phase correlation]], averaged in one pass                                                                                                                                          | `burst.load_rggb_planes`, `average_burst_planes` (new) over HW7's `estimate_shift`, `undo_shift`                         |
| ✅     | [req] | 2×2 [[Ground truth]] (R, (G1+G2)/2, B) from the average, re-mosaicked, scored with [[Bilinear demosaicing\|bilinear]] and [[Malvar-He-Cutler demosaicing\|MHC]]: [[PSNR]] and [[SSIM]] ± uncertainty                                              | `burst.planes_to_rgb` (= HW4 `quarter_rgb`, tested), HW5 `dm.*`                                                          |
| ✅     | [req] | Residual noise left in the reference, from an even/odd half split                                                                                                                                                                                 | `burst.half_split_sigma` (new), tested against σ/√N                                                                      |
| ✅     | [opt] | Same scores against a single-frame reference, to show the ranking flip, and the predicted noise share of each MSE                                                                                                                                 | HW5 `dm.expected_noise_mse`                                                                                              |
| ✅     | [opt] | Cache the burst average (`.npz`) so Part A and reruns skip the 20+ raw reads                                                                                                                                                                      | `project2.burst_average`                                                                                                 |
| ✅     | [req] | **Run on the real burst**: `set3_ISO2000`, 20 frames. Averaged-reference noise 3.5 DN, noise share of MSE 1%, so ISO 2000 is quiet enough and stays the reference (Q12)                                                                           | `uv run python project2.py --part0`; log in `misc/project2_output.txt`                                                   |
| ⬜     | [opt] | Cross-check on the base-ISO burst: does MHC − bilinear stay near 0 dB?                                                                                                                                                                            | One command: `--demosaic-burst images/iPhone16/Lightroom/Project2/Still-Life/stable/set5_ISO64`                          |
| ⬜     | [opt] | Alignment on the drifting `unstable/` burst: shifts > 1 px, phase-correlation peaks, half-split check                                                                                                                                             | Same Part 0 code: `--data full --demosaic-burst images/iPhone16/Lightroom/Project2/Still-Life/unstable`                  |
| ⬜     | [opt] | Explain why MHC doesn't beat bilinear even against the clean reference (−0.08 ± 0.05 dB): map per-tile MHC − bilinear, check the saturated apple and fungus and the fine grass. A candidate for the assignment's "stage whose cost surprises you" | `metrics.psnr_with_uncertainty(...)["tile_mse"]`; HW5 `dm.find_mhc_worse` (item 18)                                      |
| ✅     | [opt] | Decide whether to commit a cached burst average for graders (was a TODO in `project2.burst_average`)                                                                                                                                              | Not committed: Prof. McNames' notes ask for the 512 × 512 sample instead, and `output/` is already on Google Drive (Q14) |
| ⬜     | [req] | Report paragraph + crop figure (`part0_crop_busiest.png`)                                                                                                                                                                                         | HW5 `crop_figures.plot_crop_comparison`                                                                                  |

### Part A: classical pipeline

| Status | Label | Task                                                                                                                                       | Reuse                                                                                                                                                                                         |
| :----- | :---- | :----------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ✅     | [req] | [[Black level]] subtraction + saturation (measured 527.45 DN, 4095 DN)                                                                     | `linear_light.raw_to_linear_light`, `demosaic.reference_from_mosaic`                                                                                                                          |
| ⬜     | [req] | [[Defective pixel correction]]: hot/stuck map from dark frames; replace by same-color median                                               | New, small. Unblocked: `Project2/Dark_Frames/ISO2000/` and `ISO64/`                                                                                                                           |
| 🟡     | [req] | [[Lens shading]] **per Bayer channel** (R, G1, G2, B, not one gray map)                                                                    | `shading.shading_map_from_white`, `remove_shading` (currently quarter-RGB); `burst.rggb_planes` now splits the four channels                                                                  |
| ⬜     | [req] | [[White balance]] before demosaic + report paragraph on why the order matters                                                              | Still life: cloudy gains from HW4 (photo-shoot table). Detector scenes: per-scene choice (Q15)                                                                                                |
| ✅     | [req] | Bilinear demosaic, from scratch, tested                                                                                                    | `demosaic.bilinear_demosaic`, `tests/test_demosaic.py`                                                                                                                                        |
| ✅     | [req] | MHC demosaic, from scratch, tested                                                                                                         | `demosaic.mhc_demosaic`                                                                                                                                                                       |
| ⬜     | [req] | Edge-aware classical denoiser: [[Non-local means]]                                                                                         | `cv2.fastNlMeansDenoising(Colored)`, as in `make_figures_07.py` (Prof. McNames)                                                                                                               |
| ⬜     | [req] | [[Color correction matrix]] from P1                                                                                                        | Still life: cloudy1 and cloudy2 pooled CCMs from `misc/color_matrices.json` differ by up to 0.09 per entry. Use the mean of the 7 per-chart cloudy matrices, with their sd as the uncertainty |
| ⬜     | [req] | [[Tone curve]] (sRGB)                                                                                                                      | `psu_imaging.linear_to_srgb` (Prof. McNames)                                                                                                                                                  |
| ⬜     | [req] | [[Unsharp masking]]                                                                                                                        | New, few lines; pattern from `psu_imaging.isp`                                                                                                                                                |
| ⬜     | [req] | Ablation table: ≥ 3 stages removed or moved, ΔPSNR vs. ground truth ± uncertainty; include skipping black level; name one surprising stage | Lecture 7 `fig_order_matters()`; `metrics.psnr_difference` for paired ΔPSNR                                                                                                                   |
| ⬜     | [req] | Tests: stage idempotence where expected, defect map on synthetic hot pixels                                                                | `tests/test_demosaic.py` has the constant-image test                                                                                                                                          |
| ⬜     | [opt] | Compare against OpenCV's demosaic as a known-good reference                                                                                | `make_figures_07.opencv_demosaic`                                                                                                                                                             |
| ⬜     | [opt] | [[Guided filter]] or [[Bilateral filter]] as a second classical denoiser                                                                   | `cv2.ximgproc.guidedFilter`                                                                                                                                                                   |

### Part B: learned denoiser

| Status | Label | Task                                                                                                                                                                        | Reuse                                                                                                                                      |
| :----- | :---- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------- |
| ✅     | [req] | Small [[DnCNN]] (6 × 3×3 convs, 32 maps)                                                                                                                                    | `denoiser.SmallDnCNN` (Prof. McNames)                                                                                                      |
| ✅     | [req] | Training loop on patch pairs                                                                                                                                                | `denoiser.train_denoiser`, `sample_patch_pairs`                                                                                            |
| ⬜     | [req] | Noise model per burst ISO: fit var = a·s + b on single frames, convert to [[Conversion gain]] K and [[Read noise]]; validate at ISO 64 against P1 (K 0.2532 DN/e⁻, 7.24 e⁻) | `dm.estimate_noise_model` (HW5); see Q4 answer                                                                                             |
| ⬜     | [req] | Synthetic pairs from the Poisson-Gaussian model at each ISO; state count, levels, source of clean images                                                                    | `dm.restore_single_frame_noise` pattern; clean = burst averages                                                                            |
| 🟡     | [req] | Evaluate on **real** held-out burst pairs: PSNR, SSIM, [[LPIPS]] for noisy / NLM / learned, at matched ISO                                                                  | `denoiser.score_denoisers`, `metrics.py`; add `torchmetrics` LPIPS                                                                         |
| 🟡     | [req] | Residual noise of the burst-average reference, as a number                                                                                                                  | `burst.half_split_sigma`. Part 0 measured 9.8 × 10⁻⁴ linear = 3.5 DN (ISO 2000, 20 frames, RGB reference); redo on the denoising reference |
| 🟡     | [req] | Failure crop: fabricated or erased detail, and how you told which                                                                                                           | HW7 Problems 14–15, `denoiser_figures.py`, `crop_figures.py`                                                                               |
| ⬜     | [req] | Diagnose any loss to NLM honestly (training/test noise mismatch, ISO, [[Lightroom raw processing]] correlating the noise)                                                   | P1 noise-spectrum result (neighbor correlation −0.08)                                                                                      |

### Part C: deployment and the detector

| Status | Label | Task                                                                                                                                                                                           | Reuse                                                                                                                               |
| :----- | :---- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| ✅     | [req] | [[ONNX]] export with free H, W; matches PyTorch                                                                                                                                                | `onnx_export.export_denoiser`, `compare_with_pytorch`, `tests/test_onnx_export.py`                                                  |
| 🟡     | [req] | CPU latency at a stated size: mean ± spread, first run discarded                                                                                                                               | `onnx_export.time_session` (HW7 Problem 17 at 512²)                                                                                 |
| ✅     | [req] | GPU: CPU only for now; say so in the report (Q8)                                                                                                                                               | `onnx_export.hardware_description`                                                                                                  |
| ⬜     | [req] | End-to-end time of the pipeline on one full-res frame; which stage dominates; gap vs. phone                                                                                                    | `time.perf_counter` per stage in `project2.py`                                                                                      |
| ⬜     | [req] | Pretrained detector on 3 versions per scene (mine, phone JPEG, minimal raw path); fixed threshold; count, mean confidence, agreement with phone JPEG ([[IoU]] matching); justify the reference | torchvision COCO weights (Q5)                                                                                                       |
| 🟡     | [req] | Detector scene table: which scenes, lighting (sets the WB), COCO objects, what makes each hard                                                                                                 | `make_sample_data.py --tables-only` writes `misc/detector_scenes.csv` pre-filled from the files; hand columns survive re-runs (Q15) |
| ⬜     | [req] | Which stages help / are neutral / hurt the detector                                                                                                                                            | Re-run detector on ablated pipeline outputs                                                                                         |
| ⬜     | [opt] | Gradio front end for the demo                                                                                                                                                                  | `gradio` is in the learning group                                                                                                   |

### Ambition (pick one; see Q9 answer)

| Status | Label | Task                                                          | Reuse                                                                                                                            |
| :----- | :---- | :------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------- |
| 🟡     | [amb] | [[Noise2Noise]] from two **real** burst frames vs. supervised | HW7 Problem 8 did it on synthetic Gaussian copies. Do it after the required parts, unless it would change a required result (Q9) |
| ⬜     | [amb] | [[INT8 quantization]] of the ONNX model: ΔPSNR and Δlatency   | `onnxruntime.quantization.quantize_static`                                                                                       |
| ⬜     | [amb] | [[Joint demosaic and denoise]] network vs. separate stages    | `SmallDnCNN` with 4-ch packed Bayer in, 3-ch out                                                                                 |
| ⬜     | [amb] | [[Ultra-wide camera]] through the same pipeline               | P1 ultra-wide geometry run                                                                                                       |
| ⬜     | [amb] | [[Local tone mapping]], argued not measured                   | —                                                                                                                                |

---

## Deliverables

| Status | Item                                                                                                                                                                         |
| :----- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ⬜     | Public GitHub repo: README, results table, one-command reproduction, tests, history                                                                                          |
| 🟡     | `results2.json` following `misc/results2.template.json` (Part 0 filled the demosaic and camera keys: 9 of 60). Only `--data full` runs write it                              |
| 🟡     | `sample_data/` (512 × 512 × 16 burst crop + one DNG/JPG pair), README capture description, committed figures and ONNX model, repository < 100 MB (Prof. McNames' data notes) |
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

---

## Decisions and verification

Source material for the one-page decisions-and-verification statement. The assignment grades it
"on the honesty and depth of your verification, not on how little AI you used". Add a row
whenever a choice is made or a check is run.

### Decisions

| Decision                                                                                                | Why                                                                                                                                           | Rejected alternative                                                                   | Where                           |
| :------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------- | :------------------------------ |
| Demosaic ground truth from the **averaged** burst, 2×2 blocks → (R, (G1+G2)/2, B)                       | The assignment's construction: no color is interpolated, and averaging pushes the noise below the interpolation error                         | Single-frame reference (its noise is 20–26% of the MSE and penalizes MHC)              | `project2.run_part0`            |
| Average the four Bayer planes separately, all aligned with one shift measured on G1                     | A scene translation moves every half-resolution plane by the same amount, so no full-resolution intermediate is needed                        | Aligning a demosaiced image, which would put interpolation into the reference          | `burst.average_burst_planes`    |
| ISO 2000 burst for the Part 0 reference                                                                 | Measured noise share of MSE is 1%, so quiet enough (Q12)                                                                                      | Switching to ISO 64 (kept as an optional cross-check)                                  | `DEMOSAIC_BURST_DIR`            |
| Linear light unclipped while averaging; clipped to [0, 1] only after                                    | Clipping noise below black before averaging biases dark pixels upward                                                                         | Clipping each frame                                                                    | `burst.mosaic_to_rggb_planes`   |
| MHC output scored unclipped; 4-px margin                                                                | Overshoot is part of MHC's error; the margin is twice the 5×5 kernel reach (HW5)                                                              | Clipping MHC, which would hide its ringing                                             | `DEMOSAIC_MARGIN`               |
| Uncertainty of a single-image metric = standard error over 6×8 tiles; method differences paired by tile | The assignment wants an uncertainty on every number, and one image has no repeats. Tiles measure how much the number depends on scene content | Reporting no uncertainty; bootstrap over pixels (ignores spatial clustering of errors) | `metrics.py`                    |
| SSIM with Wang et al. (2004) settings: 11×11 Gaussian, σ 1.5, K1 0.01, K2 0.03                          | The published definition, so numbers compare with the literature                                                                              | scikit-image defaults (7×7 uniform window)                                             | `metrics.ssim_with_uncertainty` |
| Black level 527.45 DN measured in P1, not the 528 DN file tag                                           | Measured beats declared                                                                                                                       | The DNG tag                                                                            | `BLACK_LEVEL_DN`                |
| Every input checked against the P1 camera's LensModel                                                   | All calibration constants belong to one camera                                                                                                | Trusting folder names                                                                  | `check_lens`                    |
| One command runs on the committed sample; `results2.json` only from `--data full`                       | Prof. McNames' data notes; sample numbers must never overwrite reported ones                                                                  | Committing the 340 MB cache or every frame                                             | `--data`, `resolve_paths`       |
| Sample burst crop stored as raw DN (uint16), RGGB phase, most-detailed unclipped window                 | Every stage from black level on can still run and be ablated on it; uniform layout                                                            | Saving linear light (black level would already be baked in)                            | `sample_data.export_burst_crop` |
| Still-life WB and CCM from the cloudy charts: mean of 7 charts, sd as uncertainty (planned)             | The still life was shot under cloudy skies (Q13)                                                                                              | One round's pooled matrix (cloudy1 and cloudy2 differ by up to 0.09)                   | Part A                          |
| Noise model per ISO fitted on single burst frames, validated against P1 at ISO 64 (planned)             | It matches the exact ISOs and Lightroom profile of the test data (Q4)                                                                         | Reusing the P1 dark frames or rerunning HW7                                            | Part B                          |
| Detector labels typed as COCO names, validated; numbers accepted                                        | A typo'd name fails loudly, while a mistyped number would silently become another class                                                       | Free text                                                                              | `coco.parse_objects`            |
| Noise2Noise after the required parts; CPU-only latency                                                  | Points and time (Q8, Q9)                                                                                                                      | Orca GPU now                                                                           | —                               |

### Verification

| Check                                                                         | Compared against                                                 | Result                                                         | Where                                |
| :---------------------------------------------------------------------------- | :--------------------------------------------------------------- | :------------------------------------------------------------- | :----------------------------------- |
| `planes_to_rgb` builds the 2×2 reference                                      | HW4 `quarter_rgb` (independent code)                             | Equal to 1e-15                                                 | `test_part0.py`                      |
| Re-mosaicking reproduces the reference's own sites                            | `dm.assert_round_trip`, bit for bit                              | Runs on every Part 0 call                                      | `score_demosaicers`                  |
| Residual noise from the even/odd half split                                   | Analytic σ/√N, odd N included                                    | Within 2% (std), 3% (MAD)                                      | `test_part0.py`                      |
| PSNR value and tile uncertainty                                               | `dm.psnr`; analytic `psnr_sampling_error` for white noise        | Exact; uncertainty within its own sampling error               | `test_part0.py`                      |
| SSIM                                                                          | Closed form C2 / (σ²(1 − Σw²) + C2) for noise on a flat field    | Within 0.03                                                    | `test_part0.py`                      |
| Paired difference cancels shared variation                                    | Synthetic errors with a shared amplitude map                     | Paired sd < 0.2 × unpaired                                     | `test_part0.py`                      |
| Burst alignment and averaging                                                 | Synthetic burst with known shifts                                | Shifts within 0.06 px; scene recovered                         | `test_part0.py`                      |
| The assignment's claim that a single-frame reference ranks MHC below bilinear | Synthetic scene with known truth (lecture 7's `psu.build_scene`) | Reproduced: sign flips with averaging                          | `test_part0.py`                      |
| The same claim on real data                                                   | ISO 2000 burst, full frame                                       | Moves 0.22 dB toward MHC but doesn't flip (−0.30 → −0.08 dB)   | `misc/project2_full_data_output.txt` |
| Noise left in the real reference                                              | √N scaling                                                       | Ratio 5.29 vs √20 = 4.47; explained under Talking points       | Part 0 output                        |
| Crop phase is RGGB for every camera layout                                    | Color-coded mosaics, all four CFA patterns                       | Exact                                                          | `test_part0.py`                      |
| Crop equals the same pixels of the full frame                                 | Full-frame planes                                                | Exact                                                          | `test_part0.py`                      |
| End-to-end runs, full and sample                                              | `results2.template.json` validation; a rerun from cache          | Valid; identical numbers; sample never touches `results2.json` | `test_part0.py`                      |
| Sample run on the real crop                                                   | Your run on your machine                                         | Same numbers to every printed digit                            | `misc/project2_output.txt`           |
| COCO class list (typed by hand)                                               | torchvision's weight metadata                                    | Identical (all 91 entries)                                     | `test_sample_data.py`                |
| Printed paths never absolute                                                  | Paths outside the repo, symlinked `output/`                      | Name only / `output/...`                                       | `test_sample_data.py`                |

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

### AI tools used

- Claude Opus 5.5 (Anthropic): code, tests, docstrings and this tracker, delivered as patches that
  were reviewed and run locally before each commit.
- How it was checked: the test suite (analytic and known-good comparisons above), local runs on
  the real data, and reading the printed numbers against expectations (√N, sign of the
  MHC − bilinear difference).

### Still unsure

- Why MHC only ties bilinear on the full frame with a clean reference, yet wins by +0.11 dB on
  the crop. The candidate explanations are under Talking points.
- Whether `estimate_noise_model` is biased by Lightroom's spatially correlated noise. The ISO 64
  check against P1 will tell (Q4).
- Whether 6×8 tiles are independent enough for the standard error. Neighboring tiles share edge
  content, so the uncertainty may be slightly low.

---

## Talking points (fill in as numbers arrive)

- **Part 0 (ISO 2000, 20 frames, 2011 × 1507 reference):** against the averaged reference,
  bilinear 40.46 ± 0.71 dB and MHC 40.38 ± 0.68 dB; MHC − bilinear = −0.08 ± 0.05 dB (paired),
  noise share 1%. Against frame 0 alone: −0.30 ± 0.05 dB, noise share 20–26%. Averaging moved the
  difference 0.22 dB toward MHC, the direction the assignment predicts, but did not flip its sign.
  This is the [[Ground truth]] lesson: a noisy reference penalizes the method that amplifies
  noise. The surprise is that with noise removed MHC still only ties.
  Candidate reasons, to check:
  - The 2×2 reference samples R, G and B half a pixel apart, which weakens the high-frequency
    correlation between channels that MHC's correction relies on.
  - [[Lightroom raw processing]] already sharpened the mosaic.
  - The saturated apple and fungus break the color-correlation assumption.
- **Part 0 on the committed crop vs. the full frame:** on the 512 × 512 crop, MHC − bilinear =
  +0.11 ± 0.07 dB (averaged reference). On the full frame it was −0.08 ± 0.05 dB. The crop is
  the most detailed unclipped window, so the sign of the MHC advantage depends on scene
  content. That's what the [[Scene-sampling uncertainty]] measures, and why the reported
  numbers come from `--data full`.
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
- Lightroom's in-DNG sharpening makes the raw noise spatially correlated, which the synthetic
  Poisson-Gaussian training noise does not model: a likely reason a learned denoiser underperforms
  on real frames.
- Phone vs. mine: milliseconds on a dedicated ISP vs. seconds in Python; the dominant stage.
- Machine vs. person: which display stages ([[Tone curve]], [[Unsharp masking]]) move detector confidence.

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
