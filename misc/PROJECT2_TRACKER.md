# Project 2 tracker: an image signal processor from raw

Working document, committed with the code. Update the status column as work lands.

**Due Tue Dec 1, 2026, 5:00 pm.** 30 points, 15% of the grade. Camera: iPhone 16 Pro Max, 1× main
camera, Adobe Lightroom DNG (same as Project 1; `EXPECTED_LENS` / `lens_id` guard still applies).

Status: ✅ done · 🟡 started · ⬜ not started · ⏸ deferred.
Labels: **[req]** required by the assignment · **[opt]** optional, improves the grade or the
write-up · **[amb]** ambition points (3 pts; one solid item is enough).

---

## Critical path (two days left)

Ordered by dependency and by points. Do the **[req]** items in this order; skip **[opt]** until the
report draft exists.

1. Confirm the captures exist (table below), especially capture 3 with raw + JPEG pairs.
2. `project2.py` skeleton modeled on `project1.py` (constants at top, one flag per part, one
   command), plus `results2.json` from the template.
3. Part A pipeline as a chain of stage functions, reusing HW4/HW5 code; ablation table.
4. Part B: reuse the HW7 DnCNN and training loop; switch training noise to the P1
   Poisson-Gaussian model; evaluate on real burst pairs vs. the classical denoiser.
5. Part C: reuse `onnx_export.py` for latency; time the whole pipeline; run the detector.
6. Report (3–5 pp), statement (1 p), README, video, PDF.

---

## Photo shoots

| # | Capture | Requirement | Status | Notes |
| :- | :------ | :---------- | :----- | :---- |
| 1a | Burst, high ISO | ≥ 16 raw frames, tripod, static scene, visibly noisy | ✅ | `Project2/Still-Life/stable/set3_ISO2000` (used in HW7) |
| 1b | Burst, low / mid ISO | Same scene, 1–2 more ISO settings across the range | ❓ | See Q2: do `set1_*`, `set2_*` exist? |
| 2 | Detail scene | 1 raw at base ISO (64), fine high-contrast detail + a strongly saturated color | ❓ | HW5 used the slanted-edge target, which has no saturated color |
| 3 | Detector scenes | 10–20 scenes, raw **and** phone JPEG from one shutter press; people, cars, chairs, bottles, cups, laptops, dogs; some dim / backlit / high ISO | ❓ | See Q3: does Lightroom save the JPEG too? |
| 4 | Dark frames | Lens-capped frames for hot/stuck pixel map, ideally at each burst ISO | 🟡 | P1 has `ISO64_Dark`; high-ISO dark frames make hot pixels obvious |
| — | P1 calibration (reuse) | Black level, saturation, flat field, WB gains, CCM, K, read noise | ✅ | In P1 `results.json` / `output/project1`; see Q1 |
| amb | Ultra-wide set | Flat field, ColorChecker, a burst on the 0.5× camera | ⏸ | Only if doing the ultra-wide ambition item |

---

## TODO

### Infrastructure

| Status | Label | Task | Reuse |
| :----- | :---- | :--- | :---- |
| ⬜ | [req] | `project2.py`: one-command entry point, `--part-a/--part-b/--part-c` flags, constants at top | Layout of P1 `project1.py` |
| ⬜ | [req] | `results2.json` from `results2.template.json`; `[value, uncertainty]` pairs, `null` if not measured | Copy P1 `my_library/results.py` (template-checked writer) |
| ⬜ | [req] | Persist P1 calibration as one file (`calibration.npz`: black, saturation, per-channel shading, WB gains, CCM, K, read noise) so P2 never recomputes it | P1 `color_measurement.py`, `shading.py`, `results.json` |
| ⬜ | [req] | LaTeX tables written to `.txt` under `output/project2/latex/` | `my_library/latex_formatter.py` |
| ⬜ | [req] | README: problem, method, results table, one-command reproduction (`uv sync --group learning`, `uv run python project2.py`) | P1 README structure |
| ✅ | [req] | Commit history over four weeks | HW5–HW7 branches already show it |

### Part A: classical pipeline

| Status | Label | Task | Reuse |
| :----- | :---- | :--- | :---- |
| ✅ | [req] | Black level subtraction + saturation (measured 527.45 DN, 4095 DN) | `linear_light.raw_to_linear_light`, `demosaic.reference_from_mosaic` |
| ⬜ | [req] | Defective (hot/stuck) pixel map from a dark frame; correct by same-color median | New, small; P1 dark frames |
| 🟡 | [req] | Lens shading **per Bayer channel** (R, G1, G2, B at full res, not one gray map) | `shading.shading_map_from_white`, `remove_shading` (currently quarter-RGB) |
| ⬜ | [req] | White balance before demosaic + report paragraph on why the order matters | `white_balance.gains_from_gray`; P1 gains |
| ✅ | [req] | Bilinear demosaic, from scratch, tested | `demosaic.bilinear_demosaic`, `tests/test_demosaic.py` |
| ✅ | [req] | Malvar–He–Cutler demosaic, from scratch, tested | `demosaic.mhc_demosaic` |
| 🟡 | [req] | Demosaic scored against the 2×2 reference built from the **averaged burst** (HW5 used a box-averaged single frame) | `burst.align_to_first` + `average_burst`, then `demosaic.reference_from_mosaic` / `mosaic_reference` / `psnr` |
| ⬜ | [req] | Edge-aware classical denoiser (non-local means) | `cv2.fastNlMeansDenoising(Colored)`, as in `make_figures_07.py` (Prof. McNames) |
| ⬜ | [req] | Color correction with measured CCM | P1 pooled CCM (`color_measurement.fit_pooled_matrix`) |
| ⬜ | [req] | Tone curve (sRGB) | `psu_imaging.linear_to_srgb` (Prof. McNames) |
| ⬜ | [req] | Unsharp-mask sharpening | New, few lines; pattern from `psu_imaging.isp` |
| ⬜ | [req] | Ablation table: ≥ 3 stages removed or moved, ΔPSNR vs. ground truth with uncertainty; include skipping black level; name one surprising stage | Lecture 7 `fig_order_matters()` in `make_figures_07.py` |
| ⬜ | [req] | Tests: constant image survives demosaic exactly (exists), stage idempotence where expected, defect map on synthetic hot pixels | `tests/test_demosaic.py` |
| ⬜ | [opt] | Compare MHC/bilinear against OpenCV's demosaic as a known-good reference | `make_figures_07.opencv_demosaic` |
| ⬜ | [opt] | Guided or bilateral filter as a second classical denoiser | `cv2.ximgproc.guidedFilter` |

### Part B: learned denoiser

| Status | Label | Task | Reuse |
| :----- | :---- | :--- | :---- |
| ✅ | [req] | Small DnCNN (6 × 3×3 convs, 32 maps) | `denoiser.SmallDnCNN` (Prof. McNames) |
| ✅ | [req] | Training loop on patch pairs | `denoiser.train_denoiser`, `sample_patch_pairs` |
| ⬜ | [req] | Synthetic pairs from the **Poisson-Gaussian** model (K, read noise) at each burst ISO; state count, levels, source of clean images | HW7 used Gaussian; `demosaic.restore_single_frame_noise`, `estimate_noise_model` |
| ⬜ | [req] | Scale K / read noise to the burst ISOs (P1 fit is ISO 64 only) | See Q4; `estimate_noise_model` on the burst itself, DNG `NoiseProfile` cross-check |
| 🟡 | [req] | Evaluate on **real** held-out burst pairs: PSNR, SSIM, one perceptual metric (LPIPS) for noisy / NLM / learned, at matched ISO | `denoiser.score_denoisers`; add `torchmetrics` SSIM + LPIPS |
| ⬜ | [req] | Residual noise of the burst-average reference, as a number, and why it is small enough | `burst.half_split_noise_check`, `leave_one_out_mean` |
| 🟡 | [req] | Failure crop: fabricated or erased detail, and how you told which | HW7 Problems 14–15 (correlated noise, real frame), `denoiser_figures.py`, `crop_figures.py` |
| ⬜ | [req] | Diagnose any loss to NLM honestly (training noise mismatch, ISO, Lightroom's sharpening-like filter → correlated noise) | P1 README note on anti-correlated noise |

### Part C: deployment and the detector

| Status | Label | Task | Reuse |
| :----- | :---- | :--- | :---- |
| ✅ | [req] | ONNX export with free H, W; matches PyTorch | `onnx_export.export_denoiser`, `compare_with_pytorch`, `tests/test_onnx_export.py` |
| 🟡 | [req] | CPU latency at a stated size: mean ± spread, first run discarded | `onnx_export.time_session` (HW7 Problem 17 at 512²) |
| ⬜ | [req] | GPU latency, or state "no GPU, CPU only" | `onnx_export.hardware_description` |
| ⬜ | [req] | End-to-end time of the whole pipeline on one full-res frame; which stage dominates; gap vs. phone | `time.perf_counter` per stage in `project2.py` |
| ⬜ | [req] | Pretrained detector on 3 versions per scene (my pipeline, phone JPEG, minimal raw path); fixed threshold; count, mean confidence, agreement with phone JPEG; justify the reference | torchvision Faster R-CNN or SSDlite, COCO weights (Q5) |
| ⬜ | [req] | Which stages help / are neutral / hurt the detector | Re-run detector on ablated pipeline outputs |
| ⬜ | [opt] | Gradio front end for the demo | `gradio` is in the learning group |

### Ambition (pick one)

| Status | Label | Task | Reuse |
| :----- | :---- | :--- | :---- |
| 🟡 | [amb] | Noise2Noise from two burst frames vs. supervised | **HW7 Problem 8 already does this**: cheapest ambition item, just rerun on real pairs |
| ⬜ | [amb] | INT8 quantization of the ONNX model: ΔPSNR and Δlatency | `onnxruntime.quantization.quantize_dynamic` |
| ⬜ | [amb] | Joint demosaic + denoise network vs. separate stages | `SmallDnCNN` with 4-ch packed Bayer in, 3-ch out |
| ⬜ | [amb] | Ultra-wide camera through the same pipeline | P1 ultra-wide geometry run |
| ⬜ | [amb] | Local tone curve, argued not measured | — |

---

## Deliverables

| Status | Item |
| :----- | :--- |
| ⬜ | Public GitHub repo: README, results table, one-command reproduction, tests, history |
| ⬜ | `results2.json` following `results2.template.json` |
| ⬜ | Report, 3–5 pp: ablation table, classical vs. learned, latency, detector results, ≥ 3 crops; every number states its reference and uncertainty |
| ⬜ | Decisions-and-verification statement, 1 p: decided/rejected, AI tools and uses, how checked, still unsure |
| ⬜ | Demo video, 2–4 min: pipeline running on a raw file, before/after of one stage, one thing not in the report |
| ⬜ | Resume line, written by me |
| ⬜ | Single PDF (report + statement + resume line), repo URL and video link on page 1 |

---

## Open questions (answer inline)

1. **P1 calibration on disk.** The WB gains, CCM and shading map are computed in P1 but only the
   ΔE values reach `results.json` (and `output/` is gitignored). Is there a saved copy, or should
   `project2.py` re-run P1's color and shading steps once and cache them to `calibration.npz`?
   _Answer:_ See `./project1_output.txt`.
2. **Bursts.** HW7 used `set3_ISO2000`. Which other ISO sets exist (ISO and frame count of
   `set1_*`, `set2_*`)? Need at least one low-noise set. _Answer:_ I have sets of 20-25 photos of the same still-life scene at the following ISOs: 200, 1000, 2000 (the one used for HW7 because it had the most noise), 80 and 64.  This scene is a close up of a grassy lawn in autumn with pine cones, pine needles, large flat leaves, some bright orange fungus and a bright red apple that fell off a nearby tree.
3. **Capture 3.** Does Lightroom save DNG + JPEG from one press? If not, which app will you use,
   and is it the same 1× camera? (A different app changes the raw path; the `lens_id` guard will
   flag a different camera, not a different app.) _Answer:_ Yes, it does.
4. **Noise model at high ISO.** P1 measured K and read noise at ISO 64 only. OK to scale K by
   ISO/64 and cross-check against a fit on each burst (`estimate_noise_model`) and the DNG
   `NoiseProfile`? _Answer:_ Counter-question: Would it be faster to run HW7 over the ISO 64 burst set and use the dark frames from Project 1, despite the slightly more aggressive Lightroom "raw" processing?  Or should I retake the dark frames under this new less aggressive processing at either ISO 64 or ISO 2000?
5. **Detector.** torchvision Faster R-CNN (more accurate, slower) or SSDlite (fast)? Fixed threshold
   0.5? _Answer:_
6. **Detail scene.** Is there a base-ISO detail shot with a saturated color, or should the
   demosaic comparison run on the averaged burst only? _Answer:_ The scene has a red apple; green leaves of grass, dandelion and pine needles; and some orange fungus.
7. **`results2.template.json`.** Attached on Canvas, not in the repo yet. Please add it so the
   writer can validate against it. _Answer:_ It has been added.
8. **GPU.** Use Orca, or report CPU only? _Answer:_ For now, use the CPU.  I have access to Orca but haven't figured it out.
9. **Ambition item.** Noise2Noise (mostly done in HW7) and INT8 quantization are both cheap. Do
   both, or one? _Answer:_  Counter-question: What is remaining for the Noise2Noise ambition item?  Would implementing INT8 quantization speed up running on ONNX? 
10. **Week 1 rescore.** HW5 scored demosaicing against a box-averaged single frame. The project
    asks for the averaged burst. Rerun HW5's comparison on the burst average for the report?
    _Answer:_ Let's do this as a "Part 0" of Project 2.

---

## Talking points (fill in as numbers arrive)

- Ablation: cost of skipping black level vs. the bilinear→MHC gain, in dB, on this camera.
- Why WB precedes demosaic: MHC's gradient correction mixes channels, so unbalanced channels leak
  color into edges.
- Lightroom's in-DNG sharpening makes the raw noise spatially correlated, which the synthetic
  Poisson-Gaussian training noise does not model: a likely reason a learned denoiser underperforms
  on real frames.
- Phone vs. mine: milliseconds on a dedicated ISP vs. seconds in Python; the dominant stage.
- Machine vs. person: which display stages (tone curve, sharpening) move detector confidence.

---

## Done log

- HW5: CFA handling, 2×2 ground truth, bilinear and MHC from scratch, noise-gain analysis of both
  kernels, crop figures. Tests in `tests/test_demosaic.py`.
- HW6: PyTorch basics, receptive field, `SmallDnCNN`.
- HW7: burst load/align/average with cross-checks, supervised and Noise2Noise training, correlated
  noise and real-frame failure cases, ONNX export and CPU timing. Tests in `test_burst.py`,
  `test_denoiser.py`, `test_onnx_export.py`.
