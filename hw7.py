"""HW7: Training Without Clean Images

Run:  uv run python hw7.py                       # all frames of the burst set below
      uv run python hw7.py --deep-checks         # plus extra problem 4 checks
      uv run python hw7.py --max-frames 16       # only the first 16 (sorted by filename)
      uv run python hw7.py --burst-dir images/iPhone16/Lightroom/Project2/Still-Life/stable/set3_ISO2000

Stands alone from Project 2 but calls the same my_library functions the pipeline will use.
Methods for problems 1-3 (green sites, phase-correlation alignment, averaging) are specified
by Professor James McNames' EE 513 HW7 assignment; see my_library/burst.py for per-function
attribution. Notebook code from his Lecture 11/12 demos is credited where it is used.
The item text that opens each problem's docstring paraphrases or quotes the HW7 assignment.
"""
import argparse
import os
import textwrap

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

import my_library.burst as bu
import my_library.burst_figures as bf
import my_library.demosaic as dm
import my_library.denoiser as dn
import my_library.denoiser_figures as dnf
import my_library.image_metadata as im
import my_library.latex_formatter as lf
import my_library.noise_measurement as nm
import my_library.onnx_export as ox
import my_library.report as report
from my_library.camera_specs import IPHONE_16_PRO_MAX as cam_spec

INPUT_PATH = "images/iPhone16/Lightroom/"
OUTPUT_PATH = "output/hw7/"

# All bursts live under one folder; change only the last directory to switch ISO sets.
hw7_input_path = f"{INPUT_PATH}Project2/Still-Life/stable/"
default_burst_path = f"{hw7_input_path}set3_ISO2000"

# Saturation and black level MEASURED in Project 1 (results.json), not the file tags.
# Saturation: R, G1, G2 all clip at 4095 in the histogram tails (same as WhiteLevel here).
# Black level: 527.45 +/- 0.05 DN from the zero-exposure intercept; the files declare 528.
SATURATION_DN = cam_spec.saturation_dn          # 4095
BLACK_LEVEL_DN = 527.45       # Measured in Project 1

SHOW = False
TRAIN_NOISE_FACTOR = 4      # problem 5: training noise std = 4 x the robust (MAD) estimate from problem 4
TRAIN_SEED = 513            # fixed seed so the noisy copies are reproducible
TRAIN_SEED_2 = 2026         # problem 11: a different seed for the network's weights and patch order (same data)
PSNR_PEAK = 1.0             # linear light normalized so black = 0 and saturation = 1
EVAL_SEED = 12              # problem 12: which crops, and which fresh noise draws
EVAL_CROP, N_CROPS, N_DRAWS = 128, 8, 5     # problem 12: 128 x 128 crops; 8 random crops; 5 noise draws of one crop
CORR_SMOOTH_SIGMA = 1.0     # problem 14: smooth the white noise with a 1-pixel Gaussian
TIMING_SIZE, TIMING_RUNS, TIMING_WARMUP = 512, 10, 1   # problem 17: 512 x 512, ten timed runs after one warm-up
DENOISER_DEPTH = 6          # problem 6: six 3 x 3 convolution layers (lecture 11's stack)...
DENOISER_CHANNELS = 32      # ...with 32 channels
TRAIN_STEPS = 800           # problem 7: 800 steps of batch 16 (override with --train-steps for a quick run)
TRAIN_BATCH = 16
TRAIN_PATCH = 64            # random 64 x 64 patches...
TRAIN_FRACTION = 0.7        # ...from the left 70% of the frame; the right 30% is kept for scoring
TRAIN_LR = 1e-3             # Adam learning rate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--burst-dir", default=default_burst_path)
    ap.add_argument("--black_level", default=BLACK_LEVEL_DN, type=float, help="black level in DN")
    ap.add_argument("--max-frames", type=int, default=None, help="limit to the first N frames")
    ap.add_argument("--train-steps", type=int, default=TRAIN_STEPS, help="training steps for problem 7")
    ap.add_argument("--deep-checks", action="store_true",
                    help="also print extra problem 4 checks (where the large differences are, warping noise)")
    args = ap.parse_args()
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    burst_path = args.burst_dir
    max_frames = args.max_frames
    black_level = args.black_level

    problem = 1
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 1: load a burst (all frames, or the first max_frames) and take the same green
    sites from each."""
    paths = sorted(im.get_image_paths(burst_path))
    if not paths:
        raise SystemExit(f"{burst_path}: no raw files found")
    if max_frames is not None:
        paths = paths[:max_frames]
    im.assert_one_camera(paths)                      # same lens_id as Project 1
    isos = sorted({ int(im.raw_metadata(p).iso) for p in paths })

    stack, info = bu.load_burst_green(paths, SATURATION_DN, which=0, black_level=black_level)

    report.say(f"Burst folder: {burst_path}")
    report.key_values([("ISO", ", ".join(map(str, isos)), ""),
                   ("Bayer pattern (CFA)", info["pattern"], ""),
                   ("black level (measured, Project 1)", f"{info['black_level']}", "DN"),
                   ("saturation (measured, Project 1)", f"{info['saturation']:.0f}", "DN")])
    report.banner("DELIVERABLE", f"{problem:02d}", "frames and single-green-plane image")
    report.key_values([("frames in the burst", f"{info['n_frames']}", ""),
                   ("height of one green-plane image", f"{info['shape'][0]}", "rows"),
                   ("width of one green-plane image", f"{info['shape'][1]}", "columns"),
                   ("pixels in one green-plane image", f"{info['shape'][0] * info['shape'][1]:,}",
                    f"(1/4 of the mosaic's {info['raw_shape'][0] * info['raw_shape'][1]:,})"),
                   ("raw mosaic (height x width)", f"{info['raw_shape'][0]} x {info['raw_shape'][1]}", "pixels"),
                   ("value range after normalization", f"{stack.min():.4f} to {stack.max():.4f}", "(0 = black, 1 = saturation)")])

    problem = 2
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 2: align every frame to the first (phase correlation on a Hann-windowed pair,
    then warpAffine back). Report the median and largest shift."""
    n_frames = len(stack)
    aligned, shifts, responses = bu.align_to_first(stack)           # cv2 on the DFT-safe center crop
    cv2_shifts = shifts[1:]                                          # frame 0 is the reference
    mag = lambda v: np.hypot(v[:, 0], v[:, 1])

    # Independent estimators for cross-checks, plus cv2 on the full frame to expose its bias.
    sk_shifts = cv2_shifts - bu.crosscheck_shifts_skimage(stack, shifts)[1:]
    ecc_shifts = np.array([bu.estimate_shift_ecc(stack[0], stack[i]) for i in range(1, n_frames)])
    full = np.array([bu.estimate_shift(stack[0], stack[i], crop_to_safe_size=False)[:2]
                     for i in range(1, n_frames)])
    # Per-frame uncertainty: how far the other two estimators land from cv2 (vector length, px).
    disagree = np.nanmax([mag(cv2_shifts - sk_shifts), mag(cv2_shifts - ecc_shifts)], axis=0)
    disagree_full = np.nanmax([mag(full - sk_shifts), mag(full - ecc_shifts)], axis=0)
    safe_summary = bu.shift_summary(mag(cv2_shifts), disagree)           # used by the deliverable and the table
    full_summary = bu.shift_summary(mag(full), disagree_full)

    report.say("Shift of each frame relative to frame 0, in pixels (+dx = content moved right, "
           "+dy = content moved down). cv2 is the assignment's method (DFT-safe crop); scikit-image "
           "and ECC are independent cross-checks.")
    rows = [[i + 1, f"{cv2_shifts[i, 0]:+.3f}", f"{cv2_shifts[i, 1]:+.3f}",
             f"{sk_shifts[i, 0]:+.3f}", f"{sk_shifts[i, 1]:+.3f}",
             f"{ecc_shifts[i, 0]:+.3f}", f"{ecc_shifts[i, 1]:+.3f}",
             f"{mag(cv2_shifts[i:i + 1])[0]:.3f}", f"{disagree[i]:.3f}", f"{responses[i + 1]:.3f}"]
            for i in range(n_frames - 1)]
    report.table(["frame", "cv2 dx", "cv2 dy", "sk dx", "sk dy", "ECC dx", "ECC dy", "|cv2|", "spread", "peak"],
             rows, indent=2, left=())
    report.say("Units: px. |cv2| = length of cv2's shift; spread = largest disagreement of scikit-image or "
           "ECC from cv2; peak = cv2 correlation peak (unitless).", indent=2)

    report.banner("CHECK", "02a", "do three independent estimators agree?")
    report.table(["estimator pair", "median |difference| [px]", "largest |difference| [px]"], [
        ["cv2 vs scikit-image", f"{np.median(mag(cv2_shifts - sk_shifts)):.3f}", f"{mag(cv2_shifts - sk_shifts).max():.3f}"],
        ["cv2 vs ECC", f"{np.nanmedian(mag(cv2_shifts - ecc_shifts)):.3f}", f"{np.nanmax(mag(cv2_shifts - ecc_shifts)):.3f}"],
        ["scikit-image vs ECC", f"{np.nanmedian(mag(sk_shifts - ecc_shifts)):.3f}", f"{np.nanmax(mag(sk_shifts - ecc_shifts)):.3f}"]])
    print()
    report.table(["estimator", "median |shift| " + report.PM + " half-IQR over frames [px]"], [
        ["cv2 (DFT-safe crop)", report.pm(np.median(mag(cv2_shifts)), bu.half_iqr(mag(cv2_shifts)))],
        ["scikit-image", report.pm(np.median(mag(sk_shifts)), bu.half_iqr(mag(sk_shifts)))],
        ["ECC", report.pm(np.nanmedian(mag(ecc_shifts)), bu.half_iqr(mag(ecc_shifts)))]])

    report.banner("CHECK", "02b", "which shifts line the frames up best?")
    report.say("Score = RMS difference to frame 0 after undoing the shifts, on Gaussian-smoothed images "
           "(linear light, 0-1 scale). Lower is better; the " + report.PM + " is half the interquartile range "
           "over frames. 'Biased' = cv2 on the full frame without the DFT-safe crop.", indent=2)
    none = bu.alignment_residuals(stack, np.zeros_like(shifts))
    rows = [["no alignment", "-", report.pm(np.nanmedian(none), bu.half_iqr(none), 5), "1.000"]]
    all_shifts = {"cv2, full frame (biased)": np.vstack([[0, 0], full]),
                  "cv2, DFT-safe crop": shifts,
                  "scikit-image": np.vstack([[0, 0], sk_shifts]),
                  "ECC": np.vstack([[0, 0], np.nan_to_num(ecc_shifts)])}
    for name, sh in all_shifts.items():
        for iname, interp in (("linear", cv2.INTER_LINEAR), ("cubic", cv2.INTER_CUBIC),
                              ("lanczos4", cv2.INTER_LANCZOS4)):
            r = bu.alignment_residuals(stack, sh, interp)
            rows.append([name, iname, report.pm(np.nanmedian(r), bu.half_iqr(r), 5),
                         f"{np.nanmedian(r) / np.nanmedian(none):.3f}"])
        rows.append(None)
    report.table(["shifts from", "interpolation", "RMS difference " + report.PM + " spread", "vs. unaligned"],
             rows[:-1], indent=4, left=(0, 1))

    report.banner("CHECK", "02c", "cv2's odd-padded-size bias on this burst")
    rows = [[name, report.pm(np.median(s[:, 0]), bu.half_iqr(s[:, 0]), signed=True),
             report.pm(np.median(s[:, 1]), bu.half_iqr(s[:, 1]), signed=True)]
            for name, s in (("cv2, full frame (pads to odd width)", full), ("cv2, DFT-safe crop", cv2_shifts),
                            ("scikit-image", sk_shifts), ("ECC", ecc_shifts))]
    report.table(["method", "median dx " + report.PM + " half-IQR [px]", "median dy " + report.PM + " half-IQR [px]"], rows)
    bias = np.median(full[:, 0]) - np.median(cv2_shifts[:, 0])
    report.say(f"On the full frame cv2's dx is {bias:+.3f} px away from its own DFT-safe-crop dx; a difference near "
           "+0.5 px is cv2's odd-padding bias (the green plane's width of 2016 pixels pads to 2025), not motion.", indent=2)

    report.banner("DELIVERABLE", f"{problem:02d}", f"shift of frames 1..{n_frames - 1} relative to frame 0")
    report.key_values([
        ("median shift", report.pm(safe_summary["median"], safe_summary["median_unc"]), "px"),
        ("largest shift", report.pm(safe_summary["largest"], safe_summary["largest_unc"]),
         f"px (frame {safe_summary['worst_frame']})"),
        ("weakest cv2 correlation peak", f"{np.nanmin(responses):.3f}", f"(median {np.nanmedian(responses):.3f}, unitless)")])
    report.say(f"Shift = length sqrt(dx^2 + dy^2) of cv2's estimate on the DFT-safe crop. " + report.PM + " = "
           "disagreement of scikit-image and ECC with cv2 (median over frames for the median; at that "
           "frame for the largest). It is an estimator spread, not a statistical error bar.", indent=2)

    # LaTeX table for the write-up: full frame vs DFT-safe crop (same +/- definition for both).
    h_full, w_full = stack.shape[1:]
    h_safe, w_safe = bu.dft_safe_size(h_full), bu.dft_safe_size(w_full)
    caption = (rf"Shift of frames 1--{n_frames - 1} relative to frame 0 from \texttt{{cv2.phaseCorrelate}} "
               "on the full green plane and on its DFT-safe center crop. "
               r"The $\pm$ is the disagreement of scikit-image and ECC with cv2 (median over frames for "
               "the median; at that frame for the largest).")
    tex_path = f"{OUTPUT_PATH}p02_shift_table.tex"
    latex = lf.generate_table(
        [[rf"Full frame (${h_full} \times {w_full}$)", rf"DFT-safe crop (${h_safe} \times {w_safe}$)"],
         [lf.latex_pm(full_summary["median"], full_summary["median_unc"]),
          lf.latex_pm(safe_summary["median"], safe_summary["median_unc"])],
         [lf.latex_pm(full_summary["largest"], full_summary["largest_unc"]),
          lf.latex_pm(safe_summary["largest"], safe_summary["largest_unc"])]],
        ["Region measured", "Median shift (px)", "Largest shift (px)"],
        caption=textwrap.fill(caption, width=88, break_on_hyphens=False),   # a newline is a space to LaTeX
        output_path=tex_path, VERBOSE=False, align="lrr", label="tab:hw7_shifts", fit_to_page=True)
    print()
    report.say(f"LaTeX table needs \\usepackage{{graphicx}}; saved to {tex_path}", indent=2)


    problem = 3
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 3: average the aligned frames (the clean image) and show one frame next to the
    average, same crop, same display scale, somewhere with fine detail."""
    average = bu.average_burst(aligned)
    biased_shifts = np.vstack([[0, 0], full])                        # cv2 on the full frame
    average_biased = bu.average_aligned(stack, biased_shifts)
    margin = max(bu.valid_margin(shifts), bu.valid_margin(biased_shifts))   # same crop valid for both
    crop_size = 256
    row, col = bu.find_detail_crop(average, crop_size, margin)
    burst_name = burst_path.rstrip("/").split("/")[-1]
    fig1 = f"{OUTPUT_PATH}p{problem:02d}_frame_vs_average.png"
    fig2 = f"{OUTPUT_PATH}p{problem:02d}_dft_safe_crop_comparison.png"
    lo, hi = bf.plot_frame_vs_average(
        stack[0], average, row, col, crop_size, fig1,
        f"HW7 problem 3: one frame vs the average of {n_frames} aligned frames ({burst_name})", show=SHOW)
    _, _, dmax = bf.plot_crop_panels(
        [stack[0], average, average_biased],
        ["single frame (frame 0)", "average, DFT-safe cv2 shifts", "average, full-frame cv2 shifts (biased)"],
        row, col, crop_size, fig2,
        f"HW7 problem 3: effect of the DFT-safe crop on the {n_frames}-frame average ({burst_name})",
        window_from=1, diff_pairs=[(1, 2)], show=SHOW)

    sl = (slice(row, row + crop_size), slice(col, col + crop_size))
    n_pix = crop_size ** 2
    rel = 1 / np.sqrt(2 * (n_pix - 1))                               # relative error of a std, indep. pixels
    sigma_t = np.sqrt(stack[:, sl[0], sl[1]].astype(np.float64).var(axis=0, ddof=1)).mean()
    meas = (stack[0][sl] - average[sl]).std()
    pred = sigma_t * np.sqrt(1 - 1 / n_frames)

    report.banner("CHECK", "03a", "noise left after averaging, in the detail crop")
    report.table(["quantity (linear light, 0-1)", "value " + report.PM + " stat. [unitless]"], [
        ["std of (frame 0 - average)", report.pm(meas, meas * rel, 5)],
        ["predicted: temporal std x sqrt(1 - 1/N)", report.pm(pred, pred * rel, 5)],
        ["measured / predicted", f"{meas / pred:.2f}"]])
    report.say(f"Temporal std = mean over crop pixels of the std across the {n_frames} raw frames. " + report.PM +
           f" counts only the {n_pix} crop pixels (assumes independent pixels). A ratio above 1 means frame 0 "
           "differs from the average by more than noise (e.g. frame 0 is the only unwarped frame, and this crop "
           "was chosen for fine detail).", indent=2)

    ratios = bu.half_split_noise_check(aligned, margin)
    n_in = (aligned.shape[1] - 2 * margin) * (aligned.shape[2] - 2 * margin)
    rel_v = np.sqrt(2 / n_in)
    report.banner("CHECK", "03b", "does averaging behave like independent noise?")
    report.table(["split of the burst into two halves", "measured / predicted variance " + report.PM + " stat."], [
        ["even frames vs odd frames", report.pm(ratios["even_odd"], ratios["even_odd"] * rel_v, 2)],
        ["first half vs second half", report.pm(ratios["first_second"], ratios["first_second"] * rel_v, 2)]])
    gap = ratios["first_second"] > 1.3 * ratios["even_odd"]
    report.say("1.00 = pure independent noise. The " + report.PM + " counts only image pixels, so it is tiny; the real "
           "uncertainty is systematic. " + (
               "The first half differs from the second more than noise explains (the first/second ratio is well "
               "above even/odd), so something changed during the burst. Not investigated further; cite it in the "
               "write-up." if gap else "Both splits agree, so no change during the burst is detected."), indent=2)

    gains = bu.frame_gains(stack, margin)
    (slope, _), cov = np.polyfit(np.arange(n_frames), gains, 1, cov=True)
    report.banner("CHECK", "03c", "mean level of each frame relative to frame 0 (1.0000 = same brightness)")
    report.grid("frame", list(gains), per_row=10)
    report.key_values([("lowest", f"{gains.min():.4f}", ""), ("highest", f"{gains.max():.4f}", ""),
                   ("linear trend over the burst", report.pm(slope * (n_frames - 1), np.sqrt(cov[0, 0]) * (n_frames - 1), 4, True),
                    "(fraction; " + report.PM + " from straight-line fit scatter)")], indent=4)

    d_rms = np.sqrt(np.mean((average[sl] - average_biased[sl]) ** 2))
    report.banner("DELIVERABLE", f"{problem:02d}", "frame vs average figures")
    print(f"    figure 1 (frame vs average)               {fig1}")
    print(f"    figure 2 (DFT-safe vs full-frame crop)    {fig2}\n")
    report.key_values([("crop (rows, columns)", f"{row}:{row + crop_size}, {col}:{col + crop_size}", "green-plane pixels"),
                   ("display window", f"{lo:.4f} to {hi:.4f}", "linear light (gamma 2.2)"),
                   ("frames averaged", f"{n_frames}", ""),
                   ("RMS difference between the two averages", f"{d_rms:.5f}", "linear light, in the crop"),
                   ("figure 2 difference-panel scale", f"+/-{dmax:.5f}", "linear light")])

    problem = 4
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 4: noise in one frame = (difference of two aligned frames) / sqrt(2), estimated two ways:
    standard deviation, and median absolute deviation / 0.6745."""
    clip = 0.98                                          # ignore pixels where either frame is clipped
    scale_dn = SATURATION_DN - black_level               # linear light (0-1) -> digital numbers (DN)
    regions = bu.noise_regions(average, margin)
    crop_mask = np.zeros_like(regions["all"])
    crop_mask[sl] = True
    regions["detail crop"] = crop_mask                   # the crop shown in problem 3
    names = {"all": "all valid pixels", "flat": "flat (low gradient)", "flat_mid": "flat, mid brightness",
             "edges": "strong edges (top 10%)", "detail crop": "detail crop (problem 3)"}
    shown = ["all", "detail crop"] + (["flat", "flat_mid", "edges"] if args.deep_checks else [])
    pairs = [(2 * i, 2 * i + 1) for i in range(n_frames // 2)]    # disjoint pairs: independent noise

    est, tails = {}, {}
    for label, frames in (("aligned", aligned), ("unaligned", stack)):
        per_region = {r: [] for r in shown}
        per_tail = []
        for i, j in pairs:
            d = bu.pair_difference(frames[i], frames[j])
            ok = (frames[i] < clip) & (frames[j] < clip)
            for r in shown:
                per_region[r].append(bu.std_and_mad_sigma(d[regions[r] & ok]))
            if args.deep_checks:
                per_tail.append(bu.tail_statistics(d, regions["all"] & ok, regions["edges"]))
        est[label] = {r: np.array(v) for r, v in per_region.items()}          # (pairs, 2): std, MAD
        tails[label] = np.array(per_tail)                                     # (pairs, 3)

    def med_spread(x, scale=1.0):
        return np.median(x) * scale, bu.half_iqr(x) * scale

    report.banner("CHECK", "04a", "standard deviation vs MAD estimate of the noise sigma")
    report.say("The standard deviation squares every deviation, so it is built around the mean and a few large "
               "differences dominate it. The MAD is built around the median and ignores the few large differences."
               "For Gaussian noise the two agree (std / MAD = 1.00); a bigger ratio means some differences are much "
               f"larger than the rest. Values are the median over {len(pairs)} disjoint frame pairs (0&1, 2&3, ...), "
               f"so the pairs have independent noise; {report.PM} is half the interquartile range over pairs. "
               f"DN = digital numbers. Pixels where either frame is above {clip} (clipped) are excluded.", indent=2)
    rows = []
    for label, keys in (("aligned", shown), ("unaligned", [r for r in shown if r != "detail crop"])):
        for r in keys:
            s, m = est[label][r][:, 0], est[label][r][:, 1]
            rows.append([label, names[r], f"{int(regions[r].sum()):,}",
                         report.pm(*med_spread(s, scale_dn), 2), report.pm(*med_spread(m, scale_dn), 2),
                         report.pm(*med_spread(s / m), 2)])
        rows.append(None)
    report.table(["frames", "region", "pixels", "std sigma [DN]", "MAD sigma [DN]", "std / MAD"],
                 rows[:-1], indent=4, left=(0, 1))

    s_crop, m_crop = est["aligned"]["detail crop"][:, 0], est["aligned"]["detail crop"][:, 1]
    report.banner("CHECK", "04b", "cross-check against Problem 3 (detail crop only)")
    report.table(["quantity", "value [DN]"], [
        ["temporal std across frames (re-reported from CHECK 03a)", f"{sigma_t * scale_dn:.2f}"],
        ["pair-difference std sigma, aligned (this problem)", report.pm(*med_spread(s_crop, scale_dn), 2)],
        ["pair-difference MAD sigma, aligned (this problem)", report.pm(*med_spread(m_crop, scale_dn), 2)]])
    report.say("The first two are both standard deviations of the same noise in the same pixels, so they should "
               "agree; the temporal std also contains any frame-to-frame brightness drift.", indent=2)

    if args.deep_checks:                                    # optional: only if CHECK 04a raises questions
        report.banner("CHECK", "04c", "where do the large differences live? (--deep-checks)")
        rows = []
        for label in ("aligned", "unaligned"):
            tf, es, ea = (np.median(tails[label][:, 0]), np.nanmedian(tails[label][:, 1]),
                          np.median(tails[label][:, 2]))
            rows.append([label, f"{tf * 100:.3f} %", "0.006 %", f"{es * 100:.0f} %", f"{ea * 100:.0f} %"])
        report.table(["frames", "|diff| > 4 sigma", "Gaussian", "tail on edges", "edges' area"], rows)
        report.say("Columns: share of valid pixels whose |difference| exceeds 4 MAD-based sigmas; what Gaussian "
                   "noise would give; share of those tail pixels lying on strong edges; share of the image that "
                   "is strong edges. A tail share much larger than the edges' area points at misregistration.",
                   indent=2)

        gain = bu.bilinear_noise_gain(shifts)                                # per frame, frame 0 = 1.0
        predicted = np.array([np.sqrt((gain[i] ** 2 + gain[j] ** 2) / 2) for i, j in pairs])
        measured = est["aligned"]["all"][:, 0] / est["unaligned"]["all"][:, 0]
        report.banner("CHECK", "04d", "does warping lower the noise as predicted? (--deep-checks)")
        report.table(["aligned / unaligned std sigma, all valid pixels", "value " + report.PM + " pair spread"], [
            ["measured", report.pm(*med_spread(measured), 3)],
            ["predicted from the shifts (analytic, bilinear)",
             report.pm(np.median(predicted), bu.half_iqr(predicted), 3)]])
        report.say("Resampling averages neighboring pixels, so aligned frames carry a few percent less noise than "
                   "raw frames and the aligned sigma reads slightly low.", indent=2)

    s_all, m_all = est["aligned"]["all"][:, 0], est["aligned"]["all"][:, 1]
    ratio = np.median(s_all / m_all)
    ratio_unal = np.median(est["unaligned"]["all"][:, 0] / est["unaligned"]["all"][:, 1])
    report.banner("DELIVERABLE", f"{problem:02d}", "noise sigma from the difference of two aligned frames")
    (s_v, s_u), (m_v, m_u) = med_spread(s_all), med_spread(m_all)
    report.key_values([
        ("sigma from standard deviation", report.pm(s_v, s_u, 5),
         f"linear light (0-1) = {report.pm(s_v * scale_dn, s_u * scale_dn, 2)} DN"),
        ("sigma from MAD / 0.6745", report.pm(m_v, m_u, 5),
         f"linear light (0-1) = {report.pm(m_v * scale_dn, m_u * scale_dn, 2)} DN"),
        ("ratio std / MAD", report.pm(ratio, bu.half_iqr(s_all / m_all), 2), "(1.00 for Gaussian noise)")], indent=4)
    report.say(f"Region: all valid pixels, {len(pairs)} disjoint aligned pairs; {report.PM} = half the interquartile "
               "range over pairs (pair-to-pair spread, not a systematic uncertainty).", indent=4)
    if ratio < 1.15:
        sentence = (f"The two estimates agree to within {100 * abs(ratio - 1):.0f}%, so the aligned differences are "
                    "close to Gaussian and the alignment leaves little structure in the difference image.")
    else:
        sentence = (f"The standard deviation is {ratio:.2f}x the MAD-based value because squaring lets a few large "
                    "differences dominate it while the MAD follows the typical difference; those large differences "
                    "are most likely edges that are still slightly misaligned, so most pixels line up well but "
                    f"some do not (unaligned pairs give a ratio of {ratio_unal:.2f}).")
    report.say("Draft sentence for the write-up (edit in your own words): " + sentence, indent=4, hang=4)
    if args.deep_checks:
        tf, es, ea = (np.median(tails["aligned"][:, 0]), np.nanmedian(tails["aligned"][:, 1]),
                      np.median(tails["aligned"][:, 2]))
        report.say(f"Deep check: {es * 100:.0f}% of the large differences (> 4 sigma) lie on strong edges, which are "
                   f"{ea * 100:.0f}% of the image.", indent=4, hang=4)
    else:
        report.say("Run with --deep-checks to see where the large differences are.", indent=4)

    problem = 5
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 5: training pair = two independent Gaussian-noise copies of the clean (aligned-average) image,
    each with std 4 x the MAD-based sigma from problem 4. Report PSNR of one copy and the peak used."""
    clean = average                                       # DFT-safe aligned burst average (problem 3)
    clean_name = f"burst average of {n_frames} frames"      # what the 'clean' image really is (a reference, not truth)
    sup_name, n2n_name = "supervised", "self-supervised (Noise2Noise)"
    sigma_train = TRAIN_NOISE_FACTOR * m_v                # m_v: MAD-based sigma in linear light (problem 4)
    noisy_a, noisy_b = bu.gaussian_noisy_copies(clean, sigma_train, 2, np.random.default_rng(TRAIN_SEED))
    psnr_a = dm.psnr(noisy_a, clean, peak=PSNR_PEAK)
    psnr_b = dm.psnr(noisy_b, clean, peak=PSNR_PEAK)
    rms = lambda p: PSNR_PEAK * 10 ** (-p / 20)           # RMS error recovered from a PSNR (no recomputation)
    s_pair, m_pair = bu.std_and_mad_sigma(bu.pair_difference(noisy_a, noisy_b))   # problem 4's method on the pair
    psnr_stat = dm.psnr_sampling_error(clean.size)                                 # sampling error of a PSNR, dB
    psnr_expected = 20 * np.log10(PSNR_PEAK / sigma_train)
    psnr_expected_unc = 20 / np.log(10) * (m_u / m_v)     # from the pair-to-pair spread of the MAD estimate

    report.banner("CHECK", "05a", "are the noisy copies what we meant to make?")
    rows = [["expected: 4 x MAD sigma (problem 4)", f"{sigma_train:.5f}", "1.000"],
            ["RMS of (copy A - burst average), from its PSNR", f"{rms(psnr_a):.5f}", f"{rms(psnr_a) / sigma_train:.3f}"],
            ["RMS of (copy B - burst average), from its PSNR", f"{rms(psnr_b):.5f}", f"{rms(psnr_b) / sigma_train:.3f}"],
            ["std of (A - B) / sqrt(2): problem 4's std", f"{s_pair:.5f}", f"{s_pair / sigma_train:.3f}"],
            ["MAD of (A - B) / sqrt(2) / 0.6745", f"{m_pair:.5f}", f"{m_pair / sigma_train:.3f}"]]
    report.table(["quantity (linear light, 0-1)", "value", "/ expected"], rows)
    report.say("The last two rows apply problem 4's method to the synthetic pair: if the two noise draws are "
               "independent they must recover the noise sigma we added (ratios near 1.000).", indent=2)

    report.banner("DELIVERABLE", f"{problem:02d}", "PSNR of one noisy copy against the burst average (the clean image)")
    report.key_values([
        ("PSNR of noisy copy A", report.pm(psnr_a, psnr_stat, 3), "dB"),
        ("PSNR of noisy copy B", report.pm(psnr_b, psnr_stat, 3), "dB"),
        ("peak used", f"{PSNR_PEAK:.1f}", "(full scale: black = 0, saturation = 1)"),
        ("noise std added to each copy", f"{sigma_train:.5f}", f"linear light = {sigma_train * scale_dn:.1f} DN"),
        ("expected PSNR, 20 log10(peak / std)", report.pm(psnr_expected, psnr_expected_unc, 3), "dB")], indent=4)
    report.say(f"The 'clean image' is the {clean_name} (DFT-safe aligned): a reference, not truth. Its own noise is about "
               f"{m_v / np.sqrt(n_frames) * scale_dn:.1f} DN (the aligned single-frame MAD sigma over sqrt(N)), small next to the "
               f"{sigma_train * scale_dn:.0f} DN we add. The first {report.PM} is the sampling "
               f"error of a PSNR from {clean.size:,} pixels; the {report.PM} on the expected value comes from the "
               "pair-to-pair spread of the MAD estimate. Noise is unclipped Gaussian; the two copies use independent "
               f"draws (seed {TRAIN_SEED}).", indent=4, hang=0)
    report.say(f"PSNR depends on the peak: with the brightest pixel of the burst average ({clean.max():.3f}) as the peak instead, "
               f"the same copy scores {psnr_a + 20 * np.log10(clean.max()):.2f} dB (PSNR shifts by 20 log10 of the "
               "peak ratio because the error does not depend on the peak).", indent=4)

    problem = 6
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 6: define the network (lecture 11's plain stack: six 3 x 3 convolution layers, 32 channels, ReLU
    between them, predicting the noise) and report how many parameters it has."""
    net = dn.build_denoiser(DENOISER_DEPTH, DENOISER_CHANNELS, TRAIN_SEED)
    convs = [m for m in net.body if dn.num_params(m)]      # the layers that have weights (ReLUs have none)
    n_params = dn.num_params(net)

    report.banner("CHECK", "06a", "parameters of each convolution layer")
    rows = [[i + 1, f"{c.in_channels} -> {c.out_channels}", "x".join(map(str, c.weight.shape)),
             f"{c.weight.numel():,}", f"{c.bias.numel():,}", f"{dn.num_params(c):,}",
             f"{dn.conv_params(c.in_channels, c.out_channels):,}"] for i, c in enumerate(convs)]
    rows += [None, ["", "total", "", f"{sum(c.weight.numel() for c in convs):,}",
                    f"{sum(c.bias.numel() for c in convs):,}", f"{n_params:,}",
                    f"{dn.dncnn_params(DENOISER_DEPTH, DENOISER_CHANNELS):,}"]]
    report.table(["layer", "maps in -> out", "weight shape", "weights", "biases", "counted", "formula"],
                 rows, indent=4, left=(1,))
    report.say("counted = PyTorch's own tally. formula = C_out (C_in k^2 + 1) with k = 3: each output map has "
               "one 3 x 3 kernel per input map plus one bias.", indent=2)

    device, checks = dn.pick_device()
    report.banner("CHECK", "06b", "where training will run")
    report.key_values([("PyTorch version", checks["torch"], ""), ("CUDA available", str(checks["cuda"]), ""),
                       ("MPS (Apple GPU) available", str(checks["mps"]), "(an M1 laptop should say True)"),
                       ("device chosen", device, "(CUDA, then MPS, then CPU)")], indent=4)

    report.banner("DELIVERABLE", f"{problem:02d}", f"parameters of the {DENOISER_DEPTH}-layer, "
                                                    f"{DENOISER_CHANNELS}-channel denoiser")
    report.key_values([
        ("trainable parameters", f"{n_params:,}", f"(counted; closed form gives "
                                                  f"{dn.dncnn_params(DENOISER_DEPTH, DENOISER_CHANNELS):,})"),
        ("kernel and padding", f"{convs[0].kernel_size[0]} x {convs[0].kernel_size[1]}, pad {convs[0].padding[0]}",
         "(pad = (k - 1) / 2 keeps the output the same size)"),
        ("receptive field", f"{2 * DENOISER_DEPTH + 1} x {2 * DENOISER_DEPTH + 1}",
         "pixels (each 3 x 3 layer adds 2)")], indent=4)
    report.say(f"Layers: {DENOISER_DEPTH} convolutions (1 -> {DENOISER_CHANNELS}, {DENOISER_DEPTH - 2} of "
               f"{DENOISER_CHANNELS} -> {DENOISER_CHANNELS}, {DENOISER_CHANNELS} -> 1), a ReLU after each except "
               "the last. The output is the input minus the network's prediction of the noise (residual "
               "learning). Class from Professor McNames' lecture 11 notebooks (SmallDnCNN, depth=6, channels=32).",
               indent=4)

    mermaid = dn.mermaid_diagram(net, f"SmallDnCNN depth={DENOISER_DEPTH}, channels={DENOISER_CHANNELS}, "
                                      f"{n_params:,} parameters")
    mermaid_path = f"{OUTPUT_PATH}p06_dncnn.md"
    with open(mermaid_path, "w") as f:
        f.write(f"```mermaid\n{mermaid}\n```\n")
    report.say(f"Mermaid diagram of the network (also saved to {mermaid_path}; paste it into a README or "
               "Markdown report):", indent=4)

    problem = 7
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 7: train the denoiser the ordinary way: input noisy copy A, target the clean image, mean squared
    error. Plot the loss against step."""
    split = int(TRAIN_FRACTION * clean.shape[1])          # columns [0, split) train; [split, W) are held out

    def train_copy(target, what, seed=TRAIN_SEED):
        """Train a fresh network on input = noisy copy A and the given target. EVERYTHING else is identical
        for problems 7 and 8: same seed (so the same starting weights), same patch positions, steps, batch,
        learning rate and device; only the target differs. `seed` sets the starting weights and the patch
        order (not the data: the noisy copies are fixed); problem 11 trains again with a different seed."""
        net = dn.build_denoiser(DENOISER_DEPTH, DENOISER_CHANNELS, seed)           # a fresh initialization
        report.say(f"Training {what}, {args.train_steps} steps on {device} (one '.' per step; a status line "
                   "every 50 steps):", indent=2)
        fit = dn.train_denoiser(net, noisy_a, target, args.train_steps, TRAIN_BATCH, TRAIN_PATCH,
                                np.random.default_rng(seed + 1), col_limit=split, lr=TRAIN_LR, device=device,
                                progress=report.progress_dots(args.train_steps))
        return net, fit

    net, fit = train_copy(clean, f"{sup_name}, target = {clean_name}")
    losses = fit["losses"]
    mse_to_db = lambda mse: -10 * np.log10(mse / PSNR_PEAK ** 2)
    db_to_mse = lambda db: PSNR_PEAK ** 2 * 10 ** (-db / 10)
    rms_dn = lambda mse: np.sqrt(mse) * scale_dn                  # a typical error size, in digital numbers
    mse_train_noisy = np.mean((noisy_a[:, :split] - clean[:, :split]) ** 2)     # loss of doing nothing, measured
    first, last = losses[:10].mean(), losses[-50:].mean()

    loss_png = f"{OUTPUT_PATH}p{problem:02d}_loss_curve.png"
    dnf.plot_loss_curve(
        losses, loss_png,
        f"Problem 7: {args.train_steps} steps, batch {TRAIN_BATCH}, {TRAIN_PATCH}x{TRAIN_PATCH} patches from the left "
        f"{TRAIN_FRACTION:.0%}, Adam lr {TRAIN_LR:g}, {fit['device']}\nnoise std {sigma_train:.5f} (4 x MAD sigma), "
        "linear light", references=[(mse_train_noisy, "no denoising (measured MSE of the noisy input)")],
        show=SHOW)

    report.banner("CHECK", "07a", "what the loss did")
    report.table(["quantity", "MSE", "RMS [DN]", "PSNR equiv. [dB]"], [
        ["no denoising (measured)", f"{mse_train_noisy:.3e}", f"{rms_dn(mse_train_noisy):.1f}", f"{mse_to_db(mse_train_noisy):.2f}"],
        ["loss, first 10 steps (untrained)", f"{first:.3e}", f"{rms_dn(first):.1f}", f"{mse_to_db(first):.2f}"],
        [f"loss, last {min(50, len(losses))} steps (trained)", f"{last:.3e}", f"{rms_dn(last):.1f}", f"{mse_to_db(last):.2f}"],
        ["largest spike (loss / prior 25-step mean)", f"{dn.spike_ratio(losses):.2f}x", "", ""]])
    report.say("MSE (the loss) = mean squared difference between the network's output and the burst average (the clean image), in linear "
               "light where 1.0 = full scale. RMS = sqrt(MSE), a typical error size, here in digital numbers (DN). "
               "PSNR equivalent = -10 log10(MSE), so higher is better. 'No denoising' is the MSE of the noisy input "
               "itself, the loss of doing nothing; it equals the variance of the noise we added.", indent=2)
    crossed = dn.first_step_below(losses, mse_train_noisy)
    if first > mse_train_noisy:
        report.say("A freshly initialized network adds its own random error, so its first losses sit above doing "
                   "nothing; " + (f"the 25-step average first drops below it at step {crossed}." if crossed
                                   else "the 25-step average never dropped below it in this run."), indent=2)
    report.say("Each step's loss averages only 16 random patches, so single steps are jittery; the first and last "
               "values above are averages.", indent=2)

    hold = np.s_[:, split:]                                # the held-out right 30%
    denoised = dn.denoise_image(net, noisy_a[hold], device)
    psnr_hold_noisy, psnr_hold_net = dm.psnr(noisy_a[hold], clean[hold], PSNR_PEAK), dm.psnr(denoised, clean[hold], PSNR_PEAK)
    mse_hold_noisy, mse_hold_net = db_to_mse(psnr_hold_noisy), db_to_mse(psnr_hold_net)      # from the PSNRs
    report.banner("CHECK", "07b", f"held-out right {1 - TRAIN_FRACTION:.0%} of the frame (columns {split}-{clean.shape[1] - 1})")
    report.table(["image", "MSE", "PSNR vs burst average [dB]"], [
        ["noisy copy A (no denoising)", f"{mse_hold_noisy:.3e}", f"{psnr_hold_noisy:.2f}"],
        ["denoised by the trained network", f"{mse_hold_net:.3e}", f"{psnr_hold_net:.2f}"],
        ["improvement", f"{mse_hold_net / mse_hold_noisy:.0%} of the noise power left", f"{psnr_hold_net - psnr_hold_noisy:+.2f}"]])
    report.say(f"Peak {PSNR_PEAK:g}; no clipping of either image. These columns were never sampled for training, so "
               "the network never saw their pixels or their noise values; it only saw noise from the same generator "
               "(same Gaussian, same level). One run, one seed. This is a sanity check; the real test comes later, "
               "on real held-out burst pairs and against the classical denoiser.", indent=2)
    report.say(f"Held-out MSE {mse_hold_net:.2e} vs training loss {last:.2e}: " + (
        "the held-out error is LOWER than the training loss, so there is no sign of over-fitting (this region may "
        "simply have less fine detail)." if mse_hold_net <= last else
        f"the held-out error is {mse_hold_net / last:.1f}x the training loss, which can mean over-fitting or just a "
        "harder region; compare more regions before concluding."), indent=2)

    crop_size = 256
    crop_r, crop_c = bu.find_detail_crop(clean[hold], crop_size, margin)    # detail crop inside the held-out region
    fig2 = f"{OUTPUT_PATH}p{problem:02d}_noisy_denoised_clean.png"
    bf.plot_crop_panels([noisy_a[hold], denoised, clean[hold]],
                        ["noisy copy A (input)", "denoised by the network", f"{clean_name} (target)"], crop_r, crop_c, crop_size, fig2,
                        f"Problem 7: input, output and target in the held-out region (noise std {sigma_train:.4f})",
                        window_from=2, diff_pairs=[(0, 2), (1, 2)], diff_labels=["noisy - burst average", "denoised - burst average"],
                        origin=(0, split), show=SHOW)

    report.banner("DELIVERABLE", f"{problem:02d}", "loss curve")
    print(f"    loss curve                  {loss_png}")
    print(f"    noisy/denoised/clean/diffs  {fig2}\n")
    report.key_values([
        ("steps, batch size", f"{args.train_steps}, {TRAIN_BATCH}", f"({TRAIN_PATCH}x{TRAIN_PATCH} patches, columns 0-{split - 1})"),
        ("optimizer", f"Adam, lr {TRAIN_LR:g}", f"(fresh init, seed {TRAIN_SEED}; {fit['seconds']:.0f} s on {fit['device']})"),
        ("noise std in the training data", f"{sigma_train:.5f}", f"linear light = {sigma_train * scale_dn:.1f} DN (4 x MAD)")], indent=4)
    print()
    report.say("The loss is the mean squared error (MSE) between the network's output and the burst average (the clean image), in linear "
               "light where 1.0 = full scale; RMS = sqrt(MSE) is a typical error size.", indent=4)
    report.key_values([
        ("loss, first 10 steps (untrained)", f"{first:.2e}", f"MSE, RMS = {rms_dn(first):.1f} DN"),
        ("loss, last 50 steps (trained)", f"{last:.2e}", f"MSE, RMS = {rms_dn(last):.1f} DN"),
        ("no denoising (measured)", f"{mse_train_noisy:.2e}", f"MSE, RMS = {rms_dn(mse_train_noisy):.1f} DN")], indent=4)
    report.say(f"The noise we added has std {sigma_train * scale_dn:.1f} DN, and doing nothing leaves exactly that "
               f"error. The trained loss is {last / mse_train_noisy:.0%} of it: {1 - last / mse_train_noisy:.0%} less "
               f"noise power, {mse_to_db(last) - mse_to_db(mse_train_noisy):.2f} dB better.", indent=4)

    problem = 8
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 8: train a second copy the Noise2Noise way: same input (noisy copy A), target = the SECOND noisy copy
    (B). Change nothing else. Plot the loss against step."""
    net_n2n, fit_n2n = train_copy(noisy_b, f"{n2n_name}, target = noisy copy B")
    losses_n2n = fit_n2n["losses"]
    first_n, last_n = losses_n2n[:10].mean(), losses_n2n[-50:].mean()
    mse_ab = np.mean((noisy_a[:, :split] - noisy_b[:, :split]) ** 2)       # doing nothing: input vs target, ~2 sigma^2
    mse_floor = np.mean((noisy_b[:, :split] - clean[:, :split]) ** 2)      # a perfect denoiser: the target's own noise
    loss_png8 = f"{OUTPUT_PATH}p{problem:02d}_loss_curve.png"
    dnf.plot_loss_curve(
        losses_n2n, loss_png8,
        f"Problem 8 ({n2n_name}, target = noisy copy B): {args.train_steps} steps, batch {TRAIN_BATCH}, "
        f"{TRAIN_PATCH}x{TRAIN_PATCH} patches from the left {TRAIN_FRACTION:.0%}, Adam lr {TRAIN_LR:g}, "
        f"{fit_n2n['device']}\nnoise std {sigma_train:.5f} (4 x MAD sigma), linear light",
        references=[(mse_ab, "no denoising (input vs target, measured)"),
                    (mse_floor, "floor: the target's own noise (measured)")], show=SHOW)

    report.banner("CHECK", "08a", f"what the {n2n_name} loss did")
    report.table(["quantity", "MSE", "RMS [DN]", "PSNR equiv. [dB]"], [
        ["no denoising (noisy A vs noisy B, measured)", f"{mse_ab:.3e}", f"{rms_dn(mse_ab):.1f}", f"{mse_to_db(mse_ab):.2f}"],
        ["loss, first 10 steps (untrained)", f"{first_n:.3e}", f"{rms_dn(first_n):.1f}", f"{mse_to_db(first_n):.2f}"],
        [f"loss, last {min(50, len(losses_n2n))} steps (trained)", f"{last_n:.3e}", f"{rms_dn(last_n):.1f}", f"{mse_to_db(last_n):.2f}"],
        ["floor: a perfect denoiser (target's own noise)", f"{mse_floor:.3e}", f"{rms_dn(mse_floor):.1f}", f"{mse_to_db(mse_floor):.2f}"],
        ["largest spike (loss / prior 25-step mean)", f"{dn.spike_ratio(losses_n2n):.2f}x", "", ""]])
    report.say("The target here is noisy, so the loss cannot fall below the target's own noise power (the floor, "
               "about sigma^2), and doing nothing scores about twice that (input noise plus target noise). "
               "Noise2Noise works because that noise is independent of the input's, so the best guess is still the "
               "clean image. The part of the loss above the floor estimates the network's error against the burst "
               f"average: {last_n - mse_floor:.2e} here, against {last:.2e} for the supervised network of Problem 7 "
               "(a difference of two noisy numbers, so only roughly comparable).", indent=2)

    denoised_n2n = dn.denoise_image(net_n2n, noisy_a[hold], device)
    psnr_hold_n2n = dm.psnr(denoised_n2n, clean[hold], PSNR_PEAK)
    report.banner("CHECK", "08b", "both networks on the held-out right 30%, scored against the burst average")
    report.table(["image", "MSE", "PSNR [dB]"], [
        ["noisy copy A (no denoising)", f"{mse_hold_noisy:.3e}", f"{psnr_hold_noisy:.2f}"],
        ["Problem 7: " + sup_name + " (target: burst average)", f"{mse_hold_net:.3e}", f"{psnr_hold_net:.2f}"],
        ["Problem 8: " + n2n_name + "; target: noisy copy B", f"{db_to_mse(psnr_hold_n2n):.3e}", f"{psnr_hold_n2n:.2f}"],
        ["self-supervised minus supervised", "", f"{psnr_hold_n2n - psnr_hold_net:+.2f}"]])
    report.say("Scores are against the burst average, but the self-supervised network never saw it: its target was noisy "
               "copy B, so no clean image is used in its training. One seed and one noise draw each, so a small "
               "difference between the two networks is not evidence "
               "that either method is better; the seed-to-seed spread was not measured.", indent=2)

    fig8 = f"{OUTPUT_PATH}p{problem:02d}_supervised_vs_self_supervised.png"
    bf.plot_crop_panels([denoised, denoised_n2n, clean[hold]],
                        [f"Problem 7:\n{sup_name}", f"Problem 8:\n{n2n_name}", clean_name], crop_r, crop_c, crop_size, fig8,
                        f"Problem 8: the two denoisers in the held-out region (noise std {sigma_train:.4f})",
                        window_from=2, diff_pairs=[(0, 2), (1, 2), (1, 0)],
                        diff_labels=[f"{sup_name} - burst average", f"{n2n_name} - burst average", f"{n2n_name} - {sup_name}"],
                        origin=(0, split), show=SHOW)

    report.banner("DELIVERABLE", f"{problem:02d}", "loss curve")
    print(f"    loss curve                  {loss_png8}")
    print(f"    both denoisers + diffs      {fig8}\n")
    report.say("Identical to Problem 7 except the target: same starting weights (seed "
               f"{TRAIN_SEED}), same patch positions, {args.train_steps} steps of batch {TRAIN_BATCH}, Adam lr "
               f"{TRAIN_LR:g}, {fit_n2n['seconds']:.0f} s on {fit_n2n['device']}. Noise std "
               f"{sigma_train:.5f} = {sigma_train * scale_dn:.1f} DN.", indent=4)
    report.key_values([
        ("loss, first 10 steps (untrained)", f"{first_n:.2e}", f"MSE, RMS = {rms_dn(first_n):.1f} DN"),
        ("loss, last 50 steps (trained)", f"{last_n:.2e}", f"MSE, RMS = {rms_dn(last_n):.1f} DN"),
        ("floor: the target's own noise", f"{mse_floor:.2e}", f"MSE, RMS = {rms_dn(mse_floor):.1f} DN"),
        ("no denoising (noisy A vs noisy B)", f"{mse_ab:.2e}", f"MSE, RMS = {rms_dn(mse_ab):.1f} DN")], indent=4)

    problem = 9
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 9: the two losses settle at different levels. Say why, give the number the gap should equal, then
    check it."""
    gap_predicted = sigma_train ** 2                       # variance of the noise in the self-supervised target
    gap, gap_se = dn.paired_gap(losses_n2n, losses)        # same patches in both runs, so steps pair up
    shifted_name = f"{n2n_name} minus predicted gap"
    gap_png = f"{OUTPUT_PATH}p{problem:02d}_loss_gap.png"
    dnf.plot_loss_curve(
        {sup_name: losses, n2n_name: losses_n2n, shifted_name: losses_n2n - gap_predicted}, gap_png,
        f"Problem 9: both losses; the dashed curve is the self-supervised loss minus sigma^2 = {gap_predicted:.2e}",
        references=[(gap_predicted, "predicted gap: sigma^2 (noise variance of the target)")],
        dashed=(shifted_name,), show=SHOW)

    report.banner("CHECK", "09a", "the gap between the two settled losses")
    report.table(["quantity", "MSE (linear light)", "sqrt(MSE) [DN]"], [
        ["supervised loss, last 50 steps", f"{last:.3e}", f"{rms_dn(last):.1f}"],
        ["self-supervised loss, last 50 steps", f"{last_n:.3e}", f"{rms_dn(last_n):.1f}"],
        ["measured gap (per-step, same patches)", f"{gap:.3e} {report.PM} {gap_se:.1e}", f"{rms_dn(gap):.1f}"],
        ["predicted gap: sigma^2 = (4 x MAD sigma)^2", f"{gap_predicted:.3e}", f"{rms_dn(gap_predicted):.1f}"],
        ["noise variance actually in copy B (measured)", f"{mse_floor:.3e}", f"{rms_dn(mse_floor):.1f}"],
        ["measured gap / predicted gap", f"{gap / gap_predicted:.3f}", ""]])
    report.say("The last column is the square root, which turns each variance back into a noise std in DN: the gap is "
               "the variance of noise with the same std we added. The predicted number is exact for this setup (we "
               "chose sigma); the realized variance of copy B differs from it only by sampling error. Both networks "
               "started from the same weights and saw the same patches, so each step's two losses pair up.", indent=2)

    sentence = ("The self-supervised loss settles higher because its target is the burst average plus independent "
                "noise, so even a perfect denoiser leaves an error equal to the target's noise variance sigma^2 that no "
                "network can remove, while the supervised target carries no such noise; the gap should therefore equal "
                "sigma^2.")
    agree = abs(gap / gap_predicted - 1)
    report.banner("DELIVERABLE", f"{problem:02d}", "why the losses settle at different levels")
    report.say("Draft sentence for the write-up (edit in your own words): " + sentence, indent=4, hang=4)
    report.key_values([
        ("predicted gap: sigma^2", f"{gap_predicted:.3e}", f"(noise std {sigma_train:.5f} = {sigma_train * scale_dn:.1f} DN, squared)"),
        ("measured gap", f"{gap:.3e} {report.PM} {gap_se:.1e}", f"({gap / gap_predicted:.1%} of predicted)")], indent=4)
    report.say((f"The measured gap agrees with the prediction to within {agree:.1%}." if agree < 0.1 else
                f"The measured gap differs from the prediction by {agree:.1%}; check whether both networks had settled "
                "(look at the curves) before blaming the theory.") +
               f" Figure: {gap_png} (the dashed curve, the self-supervised loss minus sigma^2, should sit on the "
               "supervised curve).", indent=4)

    problem = 10
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 10: PSNR against the burst average (the clean image) on the held-out right 30%, for the noisy input and
    for each of the two networks. Nothing is recomputed: the three values come from CHECK 07b and CHECK 08b."""
    psnr_hold = {"noisy copy A (no denoising)": psnr_hold_noisy,
                 f"{sup_name} (target: burst average)": psnr_hold_net,
                 f"{n2n_name}; target: noisy copy B": psnr_hold_n2n}
    n_hold = noisy_a[hold].size
    psnr_hold_stat = dm.psnr_sampling_error(n_hold)

    # Real-data cross-check of the PSNR function itself against scikit-image on these three image pairs.
    images10 = (noisy_a[hold], denoised, denoised_n2n)
    ski = [peak_signal_noise_ratio(clean[hold], img, data_range=PSNR_PEAK) for img in images10]
    report.banner("CHECK", "10a", "my PSNR function vs scikit-image on the held-out arrays")
    report.table(["image", "mine [dB]", "scikit-image [dB]", "diff [dB]"],
                 [[name, f"{mine:.4f}", f"{theirs:.4f}", f"{mine - theirs:+.1e}"]
                  for (name, mine), theirs in zip(psnr_hold.items(), ski)], indent=4)
    report.say("Both compute 10 log10(peak^2 / MSE) with no clipping; they should agree to rounding "
               f"(peak {PSNR_PEAK:g}).", indent=2)

    report.banner("DELIVERABLE", f"{problem:02d}", f"PSNR vs the burst average, held-out right {1 - TRAIN_FRACTION:.0%}")
    print(f"    columns {split}-{clean.shape[1] - 1} of the green-plane image; burst average of {n_frames} frames\n")
    report.key_values([(name, report.pm(psnr, psnr_hold_stat, 3), f"dB  ({psnr - psnr_hold_noisy:+.2f} vs noisy)")
                       for name, psnr in psnr_hold.items()], indent=4)
    report.say(f"Peak {PSNR_PEAK:g} (full scale: black = 0, saturation = 1), linear light, no clipping. {report.PM} is the "
               f"sampling error from {n_hold:,} pixels; one seed and one noise draw per network, so run-to-run variation "
               f"is not included and a difference of {psnr_hold_n2n - psnr_hold_net:+.2f} dB between the two networks "
               "is not by itself evidence that either method is better.", indent=4)

    tex10 = f"{OUTPUT_PATH}p{problem:02d}_psnr_table.tex"
    pct = lf.latex_escape(f"{1 - TRAIN_FRACTION:.0%}")                           # a bare % would start a LaTeX comment
    caption10 = (f"PSNR against the burst average of {n_frames} frames on the held-out right {pct} "
                 f"of the frame (columns {split}--{clean.shape[1] - 1}), peak {PSNR_PEAK:g} (linear light, saturation "
                 f"$= 1$), unclipped. The $\\pm$ is the sampling error from {n_hold:,} pixels; one seed and one noise "
                 "draw per network.")
    latex10 = lf.generate_table(
        [list(psnr_hold),
         [lf.latex_pm(p, psnr_hold_stat) for p in psnr_hold.values()],
         [f"{p - psnr_hold_noisy:+.2f}" if k else "--" for k, p in enumerate(psnr_hold.values())]],
        ["Image", "PSNR (dB)", "vs. noisy (dB)"], caption=textwrap.fill(caption10, width=88, break_on_hyphens=False),
        output_path=tex10, VERBOSE=False, align="lrr", label="tab:hw7_psnr", fit_to_page=True)
    print()
    report.say(f"LaTeX table for the write-up (needs \\usepackage{{graphicx}}); saved to {tex10}", indent=2)


    problem = 11
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 11: train the Noise2Noise network again from a different random seed (nothing else changes: same noisy
    copies, same target, steps, batch, learning rate), score it the same way, and compare the seed-to-seed gap with
    the gap between the two methods found in item 10."""
    net_n2n_2, fit_n2n_2 = train_copy(noisy_b, f"{n2n_name}, target = noisy copy B, seed {TRAIN_SEED_2}", seed=TRAIN_SEED_2)
    last_n_2 = fit_n2n_2["losses"][-50:].mean()
    denoised_n2n_2 = dn.denoise_image(net_n2n_2, noisy_a[hold], device)
    psnr_hold_n2n_2 = dm.psnr(denoised_n2n_2, clean[hold], PSNR_PEAK)           # scored exactly like problems 7, 8, 10

    gap_methods = psnr_hold_n2n - psnr_hold_net            # item 10: self-supervised minus supervised, same seed
    gap_seeds = psnr_hold_n2n_2 - psnr_hold_n2n            # this problem: the same method, a different seed
    report.banner("CHECK", "11a", "all scores on the held-out right 30%, against the burst average")
    report.table(["network", "seed", "PSNR [dB]", "settled loss"], [
        ["noisy copy A (no denoising)", "-", report.pm(psnr_hold_noisy, psnr_hold_stat, 3), "-"],
        [f"{sup_name}", str(TRAIN_SEED), report.pm(psnr_hold_net, psnr_hold_stat, 3), f"{last:.3e}"],
        [f"{n2n_name}", str(TRAIN_SEED), report.pm(psnr_hold_n2n, psnr_hold_stat, 3), f"{last_n:.3e}"],
        [f"{n2n_name}", str(TRAIN_SEED_2), report.pm(psnr_hold_n2n_2, psnr_hold_stat, 3), f"{last_n_2:.3e}"]],
        indent=4, left=(0,))
    report.say("settled loss = mean loss over the last 50 training steps (the self-supervised losses include the "
               "target's own noise variance, so compare them with each other, not with the supervised one). The seed "
               "changes the network's starting weights and the order of the training patches; the data are the same.",
               indent=2)

    report.banner("CHECK", "11b", "the two differences")
    report.table(["difference", "PSNR [dB]", "|difference| / seed gap"], [
        ["methods (item 10): self-supervised - supervised, seed " + str(TRAIN_SEED), f"{gap_methods:+.3f}",
         f"{abs(gap_methods) / abs(gap_seeds):.1f}x" if gap_seeds else "inf"],
        [f"seeds: {n2n_name}, seed {TRAIN_SEED_2} - seed {TRAIN_SEED}", f"{gap_seeds:+.3f}", "1.0x"]], indent=4)
    report.say(f"The {report.PM} of each score ({psnr_hold_stat:.3f} dB) only reflects the {n_hold:,} scored pixels, not "
               "retraining. Two seeds give one seed-to-seed difference, a very rough measure of retraining spread: two "
               "draws from a spread s typically differ by about 1.1 s but can differ by almost nothing or by 2.5 s.",
               indent=2)

    ratio_gaps = abs(gap_methods) / abs(gap_seeds) if gap_seeds else float("inf")
    larger = "methods" if ratio_gaps > 1 else "seeds"
    if ratio_gaps >= 2:
        sentence = (f"The difference between the methods ({gap_methods:+.2f} dB) is {ratio_gaps:.1f}x the difference between "
                    f"two seeds of the same method ({gap_seeds:+.2f} dB), so the methods differ by clearly more than one "
                    "retraining moves the score, which suggests a real difference but, from only two seeds, does not "
                    "establish it.")
    elif ratio_gaps > 0.5:
        sentence = (f"The difference between {larger} is only slightly larger ({gap_methods:+.2f} dB between the methods, "
                    f"{gap_seeds:+.2f} dB between two seeds of the same method), so the two are comparable: the item 10 "
                    "gap is within retraining noise and I cannot claim that either method is better.")
    else:
        sentence = (f"The difference between two seeds of the same method ({gap_seeds:+.2f} dB) is much larger than the "
                    f"difference between the methods ({gap_methods:+.2f} dB), so the item 10 gap is well within retraining "
                    "noise and I cannot claim that either method is better.")
    report.banner("DELIVERABLE", f"{problem:02d}", "the second Noise2Noise score and what the comparison supports")
    report.key_values([
        (f"{n2n_name}, seed {TRAIN_SEED_2}", report.pm(psnr_hold_n2n_2, psnr_hold_stat, 3), f"dB  (seed {TRAIN_SEED}: {psnr_hold_n2n:.3f} dB)"),
        ("difference between seeds", f"{gap_seeds:+.3f}", "dB"),
        ("difference between methods (item 10)", f"{gap_methods:+.3f}", "dB")], indent=4)
    report.say("Draft sentence for the write-up (edit in your own words): " + sentence, indent=4, hang=4)

    problem = 12
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 12: score the Noise2Noise network on eight random 128 x 128 crops of the held-out region (variation due to
    WHERE you look), then on five fresh noise draws of one fixed crop (variation due to the noise alone)."""
    clean_hold = clean[hold]
    pad = max(margin, 16)                                  # keep crops away from region edges and the 6-px receptive field
    corners = bu.random_crop_corners(clean_hold.shape, N_CROPS, EVAL_CROP, np.random.default_rng(EVAL_SEED), margin=pad)
    crop_psnr = np.array([dm.psnr(denoised_n2n[r:r + EVAL_CROP, c:c + EVAL_CROP],
                                  clean_hold[r:r + EVAL_CROP, c:c + EVAL_CROP], PSNR_PEAK) for r, c in corners])
    fixed = corners[0]                                     # the first random crop: a neutral choice, not picked for detail
    draw_psnr = np.array(dn.fresh_noise_scores(net_n2n, clean_hold, fixed, EVAL_CROP, sigma_train, N_DRAWS,
                                               np.random.default_rng(EVAL_SEED + 1), pad=pad, peak=PSNR_PEAK, device=device))
    mean_crops, sd_crops = crop_psnr.mean(), crop_psnr.std(ddof=1)
    mean_draws, sd_draws = draw_psnr.mean(), draw_psnr.std(ddof=1)
    sd_draws_predicted = dm.psnr_sampling_error(EVAL_CROP ** 2)        # analytic noise-draw spread of one crop

    report.banner("CHECK", "12a", f"{N_CROPS} random {EVAL_CROP}x{EVAL_CROP} crops of the held-out region")
    report.say(f"Network: {n2n_name}, seed {TRAIN_SEED} (the one scored in items 8 and 10).", indent=2)
    report.table(["crop", "top-left (row, col) in the image", "PSNR [dB]"],
                 [[f"{k + 1}" + (" (fixed crop)" if k == 0 else ""), f"({r}, {c + split})", f"{p:.3f}"]
                  for k, ((r, c), p) in enumerate(zip(corners, crop_psnr))] +
                 [None, ["mean of the crops", "", f"{mean_crops:.3f}"], ["std of the crops", "", f"{sd_crops:.3f}"],
                  ["whole held-out region (item 10)", "", f"{psnr_hold_n2n:.3f}"]], indent=4, left=(0, 1))
    report.say("The crops do not overlap and sit away from the region edges. Each is a crop of the denoised region, so "
               "the network sees the pixels around it. The mean of per-crop PSNRs need not equal the PSNR of the whole "
               "region (PSNR is a logarithm of an average, so averaging in dB differs from averaging the error).", indent=2)

    report.banner("CHECK", "12b", f"{N_DRAWS} fresh noise draws of the fixed crop (noise std {sigma_train:.5f})")
    report.table(["noise draw", "PSNR [dB]"], [[k + 1, f"{p:.3f}"] for k, p in enumerate(draw_psnr)] +
                 [None, ["mean", f"{mean_draws:.3f}"], ["std (measured, 5 draws)", f"{sd_draws:.3f}"],
                  ["std predicted from the pixel count", f"{sd_draws_predicted:.3f}"]], indent=4)
    report.say(f"Predicted = (10 / ln 10) sqrt(2 / {EVAL_CROP ** 2:,} pixels), the sampling error of a PSNR from that many "
               "independent noise pixels. A standard deviation from only 5 draws is itself uncertain by about "
               f"{1 / np.sqrt(2 * (N_DRAWS - 1)):.0%}.", indent=2)

    report.banner("CHECK", "12c", "how big is each source of variation? (all in dB)")
    report.table(["source", "size [dB]", "where from"], [
        [f"location in the image (std over {N_CROPS} crops)", f"{sd_crops:.3f}", "this problem"],
        [f"noise realization (std over {N_DRAWS} draws)", f"{sd_draws:.3f}", "this problem"],
        ["retraining (|seed 2026 - seed 513|)", f"{abs(gap_seeds):.3f}", "problem 11"],
        ["method (|self-supervised - supervised|)", f"{abs(gap_methods):.3f}", "problem 10"]], indent=4, left=(0, 2))
    report.say("A difference between two scores is only worth reporting if it is clearly bigger than the sources of "
               "variation that could produce it. Which crop you score and which noise you draw move the number by "
               "different amounts.", indent=2)

    report.banner("DELIVERABLE", f"{problem:02d}", f"mean and standard deviation of the {n2n_name} score")
    report.key_values([
        (f"{N_CROPS} random {EVAL_CROP}x{EVAL_CROP} crops", f"{mean_crops:.3f} {report.PM} {sd_crops:.3f}",
         f"dB  (std across crops, n = {N_CROPS})"),
        (f"{N_DRAWS} noise draws of one crop", f"{mean_draws:.3f} {report.PM} {sd_draws:.3f}",
         f"dB  (std across draws, n = {N_DRAWS})")], indent=4)
    report.say(f"The first spread is the variation from WHERE you look (content: detail, brightness); the second is the "
               f"variation from the noise alone, and it should be near the predicted {sd_draws_predicted:.3f} dB. "
               f"{report.PM} is the sample standard deviation, not the standard error of the mean "
               f"({sd_crops / np.sqrt(N_CROPS):.3f} dB and {sd_draws / np.sqrt(N_DRAWS):.3f} dB). Scored with seed "
               f"{TRAIN_SEED}'s network; fresh noise uses seed {EVAL_SEED + 1}.", indent=4)

    problem = 14
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 14: make a correlated noise field (white Gaussian noise smoothed with a 1-pixel Gaussian, rescaled to the std
    we trained at), add it to the clean image and run the same network. Report the PSNR going in and coming out."""
    nets = {n2n_name: net_n2n, sup_name: net}                # the self-supervised network is the headline (Part 3)
    field = bu.correlated_noise(clean_hold.shape, sigma_train, CORR_SMOOTH_SIGMA, np.random.default_rng(EVAL_SEED + 2))
    psnr_in_corr, res_corr = dn.score_denoisers(nets, clean_hold + field, clean_hold, device, PSNR_PEAK)
    rho_white = nm.neighbor_correlation(noisy_a[hold] - clean_hold)         # the white noise of items 5-12, same region
    rho_corr = nm.neighbor_correlation(field)

    report.banner("CHECK", "14a", "is the noise field what we meant to make?")
    report.table(["noise", "std [DN]", "lag-1 rows", "lag-1 cols"], [
        ["white (items 5-12)", f"{rms_dn(mse_hold_noisy):.1f}", f"{rho_white[0]:+.3f}", f"{rho_white[1]:+.3f}"],
        ["smoothed with a 1-pixel Gaussian", f"{field.std() * scale_dn:.1f}", f"{rho_corr[0]:+.3f}", f"{rho_corr[1]:+.3f}"],
        ["predicted for the smoothed field", f"{sigma_train * scale_dn:.1f}", f"{np.exp(-1 / (4 * CORR_SMOOTH_SIGMA ** 2)):+.3f}",
         f"{np.exp(-1 / (4 * CORR_SMOOTH_SIGMA ** 2)):+.3f}"]], indent=4)
    report.say("lag-1 = correlation between neighboring pixels along rows / down columns. Same noise power (std) as the "
               "training noise, but neighboring pixels now move together: the smoothing "
               "puts the noise at low spatial frequencies, where real image structure lives. Predicted lag-1 correlation "
               "of Gaussian-smoothed white noise = exp(-d^2 / (4 s^2)) for distance d = 1 and smoothing s = 1 pixel.", indent=2)

    gain = lambda p_in, p_out: f"{p_out - p_in:+.2f}"
    psnr_header = ["noise (all PSNR in dB)", "in", "out: self-sup.", "out: supervised", "self-sup. gain"]

    def psnr_row(label, p_in, outs):
        """One table row: PSNR going in, out of each network, and the self-supervised gain (all dB)."""
        return [label, f"{p_in:.2f}", f"{outs[n2n_name]:.2f}", f"{outs[sup_name]:.2f}", gain(p_in, outs[n2n_name])]

    def psnr_latex(rows, caption, label, path):
        """Write and print a LaTeX version of a PSNR table (same rows as the printed table, fit to a letter page)."""
        latex = lf.generate_table(
            [[r[k] for r in rows] for k in range(5)],
            ["Noise", "In", "Out: self-supervised", "Out: supervised", "Self-supervised gain"],
            caption=textwrap.fill(caption, width=88, break_on_hyphens=False), output_path=path, VERBOSE=False,
            align="lrrrr", label=label, fit_to_page=True)
        print()
        report.say(f"LaTeX table saved to {path}", indent=2)

    pct = lf.latex_escape(f"{1 - TRAIN_FRACTION:.0%}")           # a bare % would start a LaTeX comment
    scored_on = (f"on the held-out right {pct} of the frame (columns {split}--{clean.shape[1] - 1}), against the "
                 f"{clean_name}, peak {PSNR_PEAK:g}, unclipped. Each entry has a sampling error of about "
                 f"{psnr_hold_stat:.3f} dB; one seed and one noise draw per network.")
    rows14 = [psnr_row("white (item 10)", psnr_hold_noisy, {n2n_name: psnr_hold_n2n, sup_name: psnr_hold_net}),
              psnr_row("correlated (this problem)", psnr_in_corr, {k: v[1] for k, v in res_corr.items()})]
    report.banner("CHECK", "14b", "white vs correlated noise of the same std, held-out region")
    report.table(psnr_header, rows14, indent=4)
    psnr_latex(rows14, "PSNR (dB) of the self-supervised (Noise2Noise) and supervised networks "
               "on white Gaussian noise (item 10) and on noise of the same standard deviation smoothed with a 1-pixel "
               "Gaussian (item 14), " + scored_on, "tab:hw7_corr_noise", f"{OUTPUT_PATH}p14_psnr_table.tex")

    fig14 = f"{OUTPUT_PATH}p{problem:02d}_correlated_noise.png"
    bf.plot_crop_panels([clean_hold + field, res_corr[n2n_name][0], clean_hold],
                        ["noisy: correlated noise", f"denoised: {n2n_name}", clean_name], crop_r, crop_c, crop_size, fig14,
                        f"Problem 14: correlated noise, std {sigma_train:.4f}", window_from=2, diff_pairs=[(0, 2), (1, 2)],
                        diff_labels=["noisy - burst average", "denoised - burst average"], origin=(0, split), show=SHOW)

    report.banner("DELIVERABLE", f"{problem:02d}", "PSNR in and out for correlated noise")
    report.key_values([
        ("PSNR going in", report.pm(psnr_in_corr, psnr_hold_stat, 3), "dB"),
        ("PSNR coming out (self-supervised)", report.pm(res_corr[n2n_name][1], psnr_hold_stat, 3),
         f"dB  ({res_corr[n2n_name][1] - psnr_in_corr:+.2f}; white noise: {psnr_hold_n2n - psnr_hold_noisy:+.2f})")], indent=4)
    report.say(f"Scored on the held-out region against the {clean_name}, peak {PSNR_PEAK:g}, no clipping; the supervised "
               f"network gets {res_corr[sup_name][1]:.2f} dB. Figure: {fig14}.", indent=4)

    problem = 15
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 15: run the network on one real raw frame of the burst and score it against the same clean image. It does
    much less than item 10 suggests; two separate reasons."""
    chosen = 0      # The real frame to be denoised
    real = stack[chosen][hold]          # the raw frame; frame 0 is the alignment reference (exactly in the average's coordinates)
    resid_real = real - clean_hold
    sigma_real = resid_real.std()
    psnr_in_real, res_real = dn.score_denoisers(nets, real, clean_hold, device, PSNR_PEAK)
    # Control that separates the reasons: WHITE Gaussian noise at the real frame's std (level mismatch only).
    white_real = clean_hold + np.random.default_rng(EVAL_SEED + 3).normal(0.0, sigma_real, clean_hold.shape)
    psnr_in_wr, res_wr = dn.score_denoisers(nets, white_real, clean_hold, device, PSNR_PEAK)

    shape_rows, shape_stats = [], {}
    for name, resid in (("white, training level (item 10)", noisy_a[hold] - clean_hold),
                        ("white, at the real frame's level", white_real - clean_hold),
                        (f"real raw frame {chosen} minus burst average", resid_real)):
        _, var_b = bu.variance_by_brightness(resid, clean_hold, 4)
        rho = nm.neighbor_correlation(resid)
        shape_stats[name] = (var_b[-1] / var_b[0], rho)
        shape_rows.append([name, f"{resid.std() * scale_dn:.1f}", f"{var_b[-1] / var_b[0]:.2f}x", f"{rho[0]:+.3f}", f"{rho[1]:+.3f}"])
    report.banner("CHECK", "15a", "what the real noise looks like next to the simulated noise")
    report.table(["noise", "std [DN]", "var. brightest/darkest", "lag-1 rows", "lag-1 cols"],
                 shape_rows, indent=4)
    report.say(f"var. brightest/darkest = noise variance in the brightest quarter of the image over the darkest quarter; "
               f"1.00x = the same variance at every brightness (white Gaussian noise). lag-1 = neighbor correlation "
               f"along rows / down columns. Brightness is "
               f"taken from the {clean_name}. Frame {chosen} is part of that average (weight 1/{n_frames}), so its residual "
               f"slightly understates the frame's own noise (by about {1 - np.sqrt(1 - 1 / n_frames):.1%}).", indent=2)

    rows15 = [psnr_row("white, training level (item 10)", psnr_hold_noisy, {n2n_name: psnr_hold_n2n, sup_name: psnr_hold_net}),
              psnr_row("white, at the real level", psnr_in_wr, {k: v[1] for k, v in res_wr.items()}),
              psnr_row(f"real raw frame {chosen}", psnr_in_real, {k: v[1] for k, v in res_real.items()})]
    report.banner("CHECK", "15b", "the network on simulated and real noise, held-out region")
    report.table(psnr_header, rows15, indent=4)
    psnr_latex(rows15, "PSNR (dB) of the self-supervised (Noise2Noise) and supervised networks on white Gaussian noise at the "
               "training level (item 10), white Gaussian noise at the real frame's standard deviation (control), and "
               f"real raw frame {chosen} of the burst, " + scored_on, "tab:hw7_real_frame", f"{OUTPUT_PATH}p15_psnr_table.tex")

    fig15 = f"{OUTPUT_PATH}p{problem:02d}_real_frame.png"
    bf.plot_crop_panels([real, res_real[n2n_name][0], clean_hold],
                        [f"real raw frame {chosen}", f"denoised: {n2n_name}", clean_name], crop_r, crop_c, crop_size, fig15,
                        "Problem 15: a real raw frame through the network", window_from=2, diff_pairs=[(0, 2), (1, 2)],
                        diff_labels=["real frame - burst average", "denoised - burst average"], origin=(0, split), show=SHOW)

    other = n_frames // 2                                    # a second frame, to compare with the chosen one
    loo_rows, gains15c, in_loo, in_avg = [], [], [], []
    for k in (chosen, other):
        frame_k = aligned[k][hold]                           # in the burst average's coordinates (frame 0: the raw frame)
        p_in_k, out_k = dn.score_denoisers({n2n_name: net_n2n}, frame_k, clean_hold, device, PSNR_PEAK)
        out_img, p_out_k = out_k[n2n_name]
        loo = bu.leave_one_out_mean(clean_hold, frame_k, n_frames)       # the average of the OTHER frames
        p_in_l, p_out_l = dm.psnr(frame_k, loo, PSNR_PEAK), dm.psnr(out_img, loo, PSNR_PEAK)
        for ref, pi, po in (("burst average", p_in_k, p_out_k), ("average of the other frames", p_in_l, p_out_l)):
            loo_rows.append([f"frame {k} vs {ref}", f"{pi:.2f}", f"{po:.2f}", f"{po - pi:+.2f}"])
            gains15c.append(po - pi)
        in_avg.append(p_in_k)
        in_loo.append(p_in_l)
    report.banner("CHECK", "15c", "does the choice of frame, or of reference, matter?")
    report.table(["real frame vs reference (PSNR in dB)", "in", "out", "gain"], loo_rows, indent=4, left=(0,))
    report.say(f"The network never saw any raw frame as an input or its right 30% in training; it trained on the {clean_name} "
               f"plus synthetic noise, and every frame contributes 1/{n_frames} to that average. A frame scored against the "
               "full average shares that 1/N of its own noise with the reference; scoring against the average of the OTHER "
               f"frames removes the sharing, and should lower the 'in' PSNR by 20 log10(N/(N-1)) = "
               f"{20 * np.log10(n_frames / (n_frames - 1)):.2f} dB (measured: "
               f"{np.mean(in_avg) - np.mean(in_loo):.2f} dB). Frame {other} is resampled into the average's coordinates "
               f"(a shift of under a pixel), which lowers its noise by a few percent; "
               + ("frame 0, the alignment reference, is not resampled. " if chosen == 0 else
                  f"frame {chosen} is resampled the same way. ") + f"The gains agree to within {max(gains15c) - min(gains15c):.2f} dB across "
               "all four rows.", indent=2)

    d_item10, d_wr, d_real = (psnr_hold_n2n - psnr_hold_noisy, res_wr[n2n_name][1] - psnr_in_wr,
                              res_real[n2n_name][1] - psnr_in_real)
    q, (rx, ry) = shape_stats[f"real raw frame {chosen} minus burst average"]
    shape_clause = ((f"its variance rises {q:.1f}x from the darkest to the brightest quarter of the image (shot noise)"
                     if q > 1.3 else "its variance is nearly flat across brightness") + " and " +
                    (f"neighboring pixels are correlated (lag-1 correlation {rx:+.2f} along rows, {ry:+.2f} down columns)"
                     if max(abs(rx), abs(ry)) > 0.05 else "neighboring pixels are nearly uncorrelated"))
    sentence1 = (f"The network was trained on noise {sigma_train / sigma_real:.1f}x stronger than the real frame's "
                 f"({sigma_train * scale_dn:.0f} DN against {sigma_real * scale_dn:.0f} DN), so on weakly noisy input it "
                 f"also removes real detail: even on white Gaussian noise at the real level it changes the PSNR by only "
                 f"{d_wr:+.2f} dB, against {d_item10:+.2f} dB at the training level.")
    white_like = q <= 1.3 and max(abs(rx), abs(ry)) <= 0.05
    if white_like:
        sentence2 = (f"The real noise here is close to white and uniform (variance ratio {q:.2f}x, lag-1 correlation "
                     f"{rx:+.2f} and {ry:+.2f}), so its shape does not explain the shortfall; before claiming a second reason, "
                     "look for what else differs between a real frame and simulated noise (for example misalignment or "
                     "brightness drift against the burst average).")
    else:
        sentence2 = (f"The real noise is also not the white, uniform Gaussian noise it learned: {shape_clause}, so the real "
                     f"frame changes by {d_real:+.2f} dB, {'less than' if d_real < d_wr - 0.05 else 'about the same as'} the "
                     f"{d_wr:+.2f} dB for white noise of the same std.")
    report.banner("DELIVERABLE", f"{problem:02d}", "a real raw frame through the network")
    report.key_values([
        (f"PSNR going in (real frame {chosen})", report.pm(psnr_in_real, psnr_hold_stat, 3), "dB"),
        ("PSNR coming out (self-supervised)", report.pm(res_real[n2n_name][1], psnr_hold_stat, 3),
         f"dB  ({d_real:+.2f}; item 10 white noise: {d_item10:+.2f})")], indent=4)
    report.say("Draft sentences for the write-up (edit in your own words, and check them against CHECK 15a and 15b): "
               + sentence1 + " " + sentence2, indent=4, hang=4)
    report.say(f"Scored against the same {clean_name}, held-out region, peak {PSNR_PEAK:g}, no clipping. Figure: {fig15}.",
               indent=4)

    problem = 16
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 16: export the Noise2Noise network to ONNX (dynamo=True, height and width free), load it with onnxruntime,
    run the same input through it and through PyTorch, and report the largest absolute difference and the number it
    should be compared against."""
    onnx_path = f"{OUTPUT_PATH}noise2noise_seed{TRAIN_SEED}.onnx"
    info = ox.export_denoiser(net_n2n, onnx_path)
    session = ox.load_session(onnx_path)

    report.banner("CHECK", "16a", "the exported file")
    print(f"    file    {onnx_path}")
    report.key_values([
        ("size", f"{info['size_kb']:.0f}", "KB, weights inside the file"),
        ("ONNX opset", str(info["opset"]), ""),
        ("input", info["input"][0], str(info["input"][1]).replace("'", "")),
        ("output", info["output"][0], str(info["output"][1]).replace("'", "")),
        ("extra files needed", str(len(info["external_files"])), "(0 = one self-contained file)")], indent=4)
    report.say(f"{info['nodes']} nodes: " + ", ".join(f"{n} x{info['ops'].count(n)}" for n in dict.fromkeys(info["ops"])),
               indent=4)
    report.say("height and width are names, not numbers: those two dimensions are free, so the same file runs at any "
               "image size. The batch (1) and channel (1) counts are fixed.", indent=2)

    noisy_hold = noisy_a[hold]
    t512 = noisy_hold[500:500 + TIMING_SIZE, :TIMING_SIZE]            # the 512 x 512 input used here and in problem 17
    sizes = {f"{TIMING_SIZE} x {TIMING_SIZE} crop (the input of item 17)": t512,
             f"whole held-out region {noisy_hold.shape[0]} x {noisy_hold.shape[1]}": noisy_hold,
             "odd-sized crop 301 x 257": noisy_hold[100:401, 50:307]}
    cmp = {name: ox.compare_with_pytorch(net_n2n, session, img) for name, img in sizes.items()}
    report.banner("CHECK", "16b", "ONNX vs PyTorch on the same input, at three image sizes")
    report.table(["input", "|ONNX - torch32|", "|torch32 - torch64|", "|ONNX - torch64|"],
                 [[name, f"{c['ort_vs_torch32']:.2e}", f"{c['torch32_vs_torch64']:.2e}", f"{c['ort_vs_torch64']:.2e}"]
                  for name, c in cmp.items()], indent=4, left=(0,))
    report.say("Each entry is the LARGEST absolute difference over every output pixel. torch32 = PyTorch in 32-bit floats "
               "(the file's precision), torch64 = the same weights and input in 64-bit floats, a near-exact reference.",
               indent=2)

    main = cmp[next(iter(sizes))]
    eps32 = float(np.finfo(np.float32).eps)
    report.banner("DELIVERABLE", f"{problem:02d}", "largest absolute difference, ONNX vs PyTorch")
    report.key_values([
        (f"largest |ONNX - PyTorch|, {TIMING_SIZE}x{TIMING_SIZE}", f"{main['ort_vs_torch32']:.2e}", "(linear light, 0-1)"),
        ("compare against: float32 rounding", f"{main['torch32_vs_torch64']:.2e}", "(PyTorch float32 vs float64)"),
        ("difference / (eps x largest output)", f"{main['ort_vs_torch32'] / main['eps_scale']:.1f}",
         f"(eps {eps32:.2e} x {main['out_max']:.3f} = {main['eps_scale']:.1e})")], indent=4)
    report.say("Draft sentence for the write-up (edit in your own words): ONNX and PyTorch both compute in 32-bit floats but "
               "add up each convolution's products in different orders, so the two differ by rounding, not by error; the "
               f"difference ({main['ort_vs_torch32']:.1e}) should be about the size of float32's own rounding error for this "
               f"network and input ({main['torch32_vs_torch64']:.1e}, the distance from PyTorch float32 to float64), "
               f"{main['ort_vs_torch32'] / main['eps_scale']:.1f} float32 epsilons of the output, and it is "
               f"{main['ort_vs_torch32'] * 255:.1e} of one 8-bit gray level "
               "(1/255), far too small to matter.", indent=4, hang=4)

    problem = 17
    print(f"\n*~*~*~*~*~*~*~*~*~*~ Problem {problem} ~*~*~*~*~*~*~*~*~*~*")
    """Item 17: time one forward pass at 512 x 512 through onnxruntime: ten runs after one warm-up run that is thrown
    away. Report the mean and standard deviation, the image size and the hardware."""
    seconds, warm = ox.time_session(session, t512, runs=TIMING_RUNS, warmup=TIMING_WARMUP)
    ms, warm_ms = seconds * 1e3, warm * 1e3
    hw = ox.hardware_description(session)
    report.banner("CHECK", "17a", f"{TIMING_RUNS} timed runs ({TIMING_WARMUP} warm-up run thrown away)")
    report.table(["run", "time [ms]"], [["warm-up (discarded)", f"{warm_ms[0]:.1f}"]] + [None] +
                 [[k + 1, f"{t:.1f}"] for k, t in enumerate(ms)], indent=4, left=(0,))
    report.say("The first call is slower (memory is allocated and kernels are chosen on first use), which is why it is "
               "not counted.", indent=2)
    report.banner("DELIVERABLE", f"{problem:02d}", "time of one forward pass through onnxruntime")
    report.key_values([
        ("time per forward pass", f"{ms.mean():.1f} {report.PM} {ms.std(ddof=1):.1f}", f"ms  (mean {report.PM} std of {TIMING_RUNS} runs)"),
        ("range", f"{ms.min():.1f} to {ms.max():.1f}", "ms"),
        ("image size", f"{TIMING_SIZE} x {TIMING_SIZE}", "pixels, 1 channel, float32, batch 1"),
        ("throughput", f"{TIMING_SIZE * TIMING_SIZE / 1e6 / seconds.mean():.1f}", "megapixels per second")], indent=4)
    report.say(f"Hardware: {hw['cpu']}, {hw['logical_cores']} logical cores, {hw['machine']}.", indent=4)
    report.say(f"Software: onnxruntime {hw['onnxruntime']} ({hw['provider']}), {hw['os']}, Python {hw['python']}.", indent=4)
    report.say(f"The model file is {onnx_path}. The spread is the run-to-run variation on this machine at this moment "
               "(other programs, power mode and heat all move it); another computer or a GPU needs its own numbers.",
               indent=4)
