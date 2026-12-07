"""EE 513 Project 2: an image signal processor from raw, with results written to results2.json.

    uv sync --group learning               # PyTorch, onnxruntime, torchmetrics (bare `uv sync` removes them)
    uv run python project2.py              # every implemented part, on the committed sample (the one command)
    uv run python project2.py --part0      # only Part 0: demosaicing rescored on the averaged burst
    uv run python project2.py --data full  # the full capture set in images/ (writes results2.json)
    uv run python project2.py --help       # all options

Data. By default every part runs on sample_data/, which is committed: a 512 x 512 crop of 16
burst frames (.npy, raw DN) and one full raw frame with its JPEG, made by make_sample_data.py.
Per Prof. McNames' Project 2 notes ("Data vs. Code in git repos"), "Your one-command
reproduction should run on these, not on the full set." Sample runs write to
output/project2/sample/ (results there too); --data full reads images/ (not committed) and
writes the reported numbers to results2.json.

Layout follows EE513_Project1/project1.py: defaults are named constants at the top, each part
is a run_* function that returns a dict of results2.json entries, and the entries are merged
and written once at the end through my_library.results, which refuses to write anything that
does not match misc/results2.template.json. --no-results computes and prints without writing.

Parts (PROJECT2_TRACKER.md tracks status):
    calibration  Dark frames, flat fields, photon transfer -> calibration/ (--calibrate;
           --data full only; the sample run uses the committed calibration/).
    noise_iso  K vs. ISO over every still-life burst, the camera's NoiseProfile, and whether the
           raw noise is white (neighbor correlation, K from block means). Review R1.
    part0  Demosaicing scored against the 2x2 reference built from the AVERAGED burst
           (Week 1 / HW5 redone the way [Assignment] asks).
    part_a Classical pipeline (my_library.isp), stage ablation against the burst truth, and
           the full-resolution run on the committed detector frame.
    part_b Learned denoiser against the classical one.     (not yet implemented)
    part_c ONNX latency and the detector comparison.       (not yet implemented)

[Assignment] = Professor James McNames, "Project 2: An Image Signal Processor From Raw,"
EE 513 Image Formation and Computational Imaging, Portland State University, Fall 2026 (Canvas).
Text in quotation marks below is quoted from it; section names refer to its headings.

Attribution: the 2x2 ground-truth construction and the instruction to build it from the
averaged burst are Professor McNames' ([Assignment], "Where ground truth comes from";
07_build_an_isp.ipynb), as are psu_imaging.mosaic_rggb and the burst-averaging method (HW7).
Written with help from Claude (Anthropic).
"""
import argparse
import contextlib
import functools
import io
import resource
import shutil
import sys
import textwrap
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

import my_library.burst as bu
import my_library.calibration as cal
import my_library.crop_figures as cf
import my_library.demosaic as dm
import my_library.denoiser as dn
import my_library.demo as demo
import my_library.detector as det
import my_library.image_metadata as meta
import my_library.isp as isp
import my_library.isp_figures as ifig
import my_library.learned as lrn
import my_library.latex_formatter as lf
import my_library.metrics as mt
import my_library.onnx_export as ox
import my_library.noise_iso as nx
import my_library.report as report
import my_library.results as res
import my_library.sample_data as sd

DEFAULT_IMAGES = Path("images/iPhone16/Lightroom")
PROJECT2_IMAGES = DEFAULT_IMAGES / "Project2"
DETECTOR_SCENES_DIR = PROJECT2_IMAGES / "Detector_Scenes"      # DNG + JPG pairs, same stem
DARK_FRAMES_DIR = PROJECT2_IMAGES / "Dark_Frames"               # ISO2000/, ISO64/ (current Lightroom profile)
DEFAULT_OUTPUT = Path("output/project2")
# Committed sample data (make_sample_data.py writes it; the default run reads it).
SAMPLE_DIR = Path("sample_data")
SAMPLE_BURST = SAMPLE_DIR / "still_life_set3_ISO2000_crop512_16frames.npy"   # + .json sidecar
PROJECT1_REPOSITORY_URL = "https://github.com/valefleur/EE513_Project1"
# Every input must come from the Project 1 camera (LensModel in the DNG).
EXPECTED_LENS = "iPhone 16 Pro Max back camera 6.765mm f/1.78"

# Raw levels MEASURED in Project 1 (results.json), not the file tags (black declared 528 DN).
BLACK_LEVEL_DN, BLACK_LEVEL_SD_DN = 527.45, 0.05
SATURATION_DN = 4095
# Photon transfer MEASURED in Project 1 at ISO 64 (results.json): conversion gain and read noise.
P1_K_ISO64, P1_K_ISO64_SD, P1_READ_E = 0.2532, 0.0013, 7.24

# ---- Part 0: the still-life burst whose average is the demosaicing ground truth ----
# Change this one line to switch bursts. Sets of 20-25 frames exist at ISO 64, 80, 200, 1000
# and 2000; ISO 2000 is HW7's set. A lower ISO leaves less noise in the reference.
STILL_LIFE_BURSTS = PROJECT2_IMAGES / "Still-Life/stable"
# Still-Life/unstable: tripod sinking into mud, > 1 px drift across the set (alignment stress test).
DEMOSAIC_BURST_DIR = STILL_LIFE_BURSTS / "set3_ISO2000"
PSNR_PEAK = 1.0          # linear light normalized so black = 0 and saturation = 1
DEMOSAIC_MARGIN = 4      # px excluded on every side: twice the 2-px reach of the 5x5 MHC kernels (HW5)
ALIGN_EDGE = 4           # extra plane px cut after alignment: a Fourier shift's edge ringing (review R17)
COSITE_MARGIN = 16       # px, for the Fourier-shifted (co-sited) reference: its edge ringing reaches further
CROP_SIZE = 96           # px, the magnified crop figure

# ---- Calibration and Part A ----
# White flat-field pairs taken with the current Lightroom profile (PTC + lens shading).
LINEARITY_DIR = DEFAULT_IMAGES / "Project3/linearity"
STILL_LIFE_LIGHTING = "cloudy"         # the still life was shot under overcast sky (Q13)
SAMPLE_SCENE = SAMPLE_DIR / "APC_0689.dng"   # committed detector frame: the full-resolution run
SCENE_TABLE = Path("misc/detector_scenes.csv")
ABLATION_MARGIN = 8      # px, display image: MHC reach plus the unsharp-mask kernel
ABLATION_CROP = 160      # px, the ablation crop figure

# ---- Noise vs. ISO (review R1): every still-life burst, a central crop of each ----
NOISE_ISO_CROP = 1024    # plane px per side (2048 x 2048 mosaic): ~65k blocks of 8 x 8, ample for the fits

# ---- Part B ----
PARTB_CROP = 512         # plane px per side (1024 x 1024 mosaic) of each burst kept aligned in memory
FULL_PLANE_SHAPE = (1511, 2015)   # plane shape of a full iPhone frame (3024 x 4032 BGGR after the RGGB crop)
PARTB_MARGIN = 8         # px, display image (as Part A)
PARTB_CROP_FIG = 128     # px, the failure-crop figures
SAMPLE_TRAIN_STEPS = 400  # a quick demo when no committed model exists; full runs use learned.STEPS
MODEL_PATH = Path("models/dncnn_bayer_vst.pt")   # committed after a --data full run; sample runs load it
N2N_MODEL_PATH = Path("models/dncnn_n2n.pt")    # the Noise2Noise model (ambition item), likewise
N2N_WINDOW = 384         # plane px per side of each Noise2Noise training window
N2N_COLS = (64, FULL_PLANE_SHAPE[1] - 64 - N2N_WINDOW)   # left and right of the central test crop


def data_label(args):
    """One line saying which data a part ran on, printed by every part (and in figure titles)."""
    if args.data == "sample":
        return f"COMMITTED SAMPLE ({report.rel(SAMPLE_DIR)}/: 512 x 512 x 16 burst crop, one raw/JPEG pair)"
    return f"FULL CAPTURE SET ({report.rel(PROJECT2_IMAGES)}/, not in the repository)"


def announce(args, part):
    """Print the part's data line; returns the short form for titles and captions."""
    report.say(f"[{part}] data: {data_label(args)}", indent=2, hang=4)
    return "committed 512 x 512 crop" if args.data == "sample" else "full frames"


# =============================================================================
# Part 0: demosaicing rescored against the averaged burst
# =============================================================================

def check_lens(paths, expected_lens):
    """Stop unless every file in `paths` is one camera and that camera is `expected_lens`.

    meta.assert_one_camera (Prof. McNames' lens_id assertion) checks the series agrees with
    itself; the comparison with EXPECTED_LENS checks it is the camera Project 1 calibrated.
    expected_lens "any" skips the second check.
    """
    meta.assert_one_camera(paths)
    lens = meta.camera_identity(paths[0])["lens_model"]
    if expected_lens.lower() != "any" and lens != expected_lens:
        raise SystemExit(f"{report.rel(paths[0])} is {lens!r}, not the Project 1 camera {expected_lens!r}. "
                         "Nothing was written. Use --expected-lens to override on purpose.")
    return lens


def part0_source(args):
    """Where Part 0's burst comes from, as a dict the rest of Part 0 uses without caring which.

    --data sample: the committed crop (sample_data/, raw DN, RGGB), checked against
    EXPECTED_LENS through its sidecar. --data full: the raw files in --demosaic-burst, checked
    with check_lens. Either way "frames" is a function returning a fresh generator of
    (4, h, w) linear-light planes, one frame at a time.

    Returns
    -------
    dict with name, where, lens, isos, files, frames, cache (.npz path, or None for the sample),
    origin (plane row, col of the burst's top-left in the full frame) and full_plane_shape (the
    full frame's plane shape; None for the full set, where the burst IS the full frame).
    """
    if args.data == "sample":
        if not Path(args.sample_burst).exists():
            raise SystemExit(f"{report.rel(args.sample_burst)} not found. Run `uv run python make_sample_data.py` once on the "
                             "machine with images/ (or use --data full).")
        stack, info = sd.load_burst_sample(args.sample_burst)
        stack = stack[:args.max_frames]
        if args.expected_lens.lower() != "any" and info["lens_model"] != args.expected_lens:
            raise SystemExit(f"{report.rel(args.sample_burst)} is from {info['lens_model']!r}, not {args.expected_lens!r}")
        return {"name": Path(args.sample_burst).stem, "where": f"{report.rel(args.sample_burst)} (crop of {info['source_dir']})",
                "lens": info["lens_model"], "isos": [info["iso"]], "files": info["files"][:len(stack)],
                "frames": lambda: (bu.mosaic_to_rggb_planes(m, info["cfa_pattern"], args.black_level, args.saturation)
                                   for m in stack),
                "cache": None, "origin": tuple(info.get("origin_plane_row_col", (0, 0))),
                "full_plane_shape": (full_plane_shape(info["full_frame_shape"], info.get("camera_cfa_pattern", "RGGB"))
                                     if "full_frame_shape" in info else None)}
    return burst_source(Path(args.demosaic_burst), args)


def burst_source(burst_dir, args, crop=None, at=None):
    """A burst folder of raw files as the source dict part0_source describes.

    crop=None: full frames, cached as .npz under output/part0 (Part 0 and Part A). crop=size:
    the central size x size plane pixels of every frame, not cached (the noise sweep, which
    needs noise statistics, not the whole scene), or the window whose top-left plane pixel is
    `at` (row, col) (Part B's Noise2Noise training windows). Every file is checked with check_lens.
    """
    paths = sorted(meta.get_image_paths(burst_dir))[:args.max_frames]
    if len(paths) < 2:
        raise SystemExit(f"{report.rel(burst_dir)}: need at least two raw frames, found {len(paths)}")
    load = lambda p: bu.load_rggb_planes(p, args.black_level, args.saturation)[0]
    if crop is None:
        frames, cache, origin = (lambda: (load(p) for p in paths)), args.output / "part0" / f"burst_average_{burst_dir.name}.npz", (0, 0)
    else:
        def cut(planes):
            r0, c0 = at if at is not None else (max((planes.shape[1] - crop) // 2, 0), max((planes.shape[2] - crop) // 2, 0))
            return planes[:, r0:r0 + crop, c0:c0 + crop]
        frames, cache, origin = (lambda: (cut(load(p)) for p in paths)), None, at
    return {"name": burst_dir.name, "where": report.rel(burst_dir), "lens": check_lens(paths, args.expected_lens),
            "isos": sorted({int(meta.raw_metadata(p).iso) for p in paths}),
            "files": [Path(p).name for p in paths], "paths": paths, "frames": frames, "cache": cache,
            "origin": origin, "full_plane_shape": None}


def full_plane_shape(mosaic_shape, pattern):
    """Plane shape of a full frame after the RGGB crop (dm.align_to_rggb): ((H - dr) // 2, (W - dc) // 2)."""
    dr, dc = dm.rggb_offset(pattern)
    return ((mosaic_shape[0] - dr) // 2, (mosaic_shape[1] - dc) // 2)


def align_interp(args):
    """The resampling used to align burst frames and to move truths (review R17): burst.FOURIER
    (all-pass, the default) or bilinear (--align bilinear, the construction before R17)."""
    return bu.FOURIER if getattr(args, "align", "fourier") == "fourier" else cv2.INTER_LINEAR


def burst_average(source, black_level, saturation, recompute=False, interpolation=None):
    """Aligned four-plane average of a burst (bu.average_burst_planes), cached for the full set.

    The full set's cache (source["cache"], .npz) is used only if it was made from the same
    files with the same black level and saturation; otherwise (or with recompute=True) the
    burst is re-read, one frame at a time, and the cache is rewritten. The sample has no cache:
    16 frames of 512 x 512 average in well under a second.

    The full-set cache (~340 MB) is not committed: the project notes ask for the committed
    sample instead, and output/ lives on Google Drive.

    Returns the dict from bu.average_burst_planes, plus "files" (list of file names).
    """
    files, cache = source["files"], source["cache"]
    interpolation = bu.FOURIER if interpolation is None else interpolation
    align = "fourier" if interpolation == bu.FOURIER else "bilinear"
    if cache is not None and cache.exists() and not recompute:
        z = np.load(cache, allow_pickle=False)
        cached_align = str(z["align"]) if "align" in z.files else "bilinear"     # caches before R17 were bilinear
        if list(z["files"]) == files and float(z["black"]) == black_level and float(z["sat"]) == saturation \
                and cached_align == align:
            print(f"  burst average loaded from cache {report.rel(cache)} (--recompute to rebuild)")
            out = {k: z[k] for k in ("mean", "mean_even", "mean_odd", "first", "shifts", "responses")}
            out.update(n=int(z["n"]), n_even=int(z["n_even"]), n_odd=int(z["n_odd"]), files=files)
            return out
    print(f"  aligning ({align} shifts) and averaging {len(files)} frames (one pass, one frame in memory) ...")
    out = bu.average_burst_planes(source["frames"](), interpolation)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, files=np.array(files), black=black_level, sat=saturation, align=align,
                 **{k: out[k] for k in ("mean", "mean_even", "mean_odd", "first", "shifts", "responses",
                                        "n", "n_even", "n_odd")})
    out["files"] = files
    return out


def score_demosaicers(reference, margin, tiles):
    """Re-mosaic `reference`, demosaic it with bilinear and MHC, and score both against it.

    Returns {"Bilinear": {...}, "Malvar-He-Cutler": {...}} where each value holds "image",
    "psnr" (psnr_with_uncertainty dict) and "ssim" (ssim_with_uncertainty dict), and
    "difference": (MHC - bilinear dB, paired sd).
    """
    mosaic = dm.mosaic_reference(reference)
    dm.assert_round_trip(reference, mosaic)                # sampling grid == reading grid, bit for bit
    out = {}
    for name, fn in (("Bilinear", dm.bilinear_demosaic), ("Malvar-He-Cutler", dm.mhc_demosaic)):
        img = fn(mosaic)
        out[name] = {"image": img,
                     "psnr": mt.psnr_with_uncertainty(img, reference, PSNR_PEAK, margin, tiles),
                     "ssim": mt.ssim_with_uncertainty(img, reference, PSNR_PEAK, margin, tiles)}
    out["difference"] = mt.psnr_difference(out["Malvar-He-Cutler"]["psnr"], out["Bilinear"]["psnr"])
    return out


def run_part0(args):
    """Part 0: bilinear vs. MHC against the 2x2 reference built from the averaged burst.

    Why ([Assignment], "Where ground truth comes from"): a demosaicer cannot be scored against
    a demosaiced image, "because that reference was interpolated too", so each 2x2 block of the
    raw mosaic becomes one pixel (R, mean of the two greens, B) in which no color was invented.
    The assignment then asks: "Build it from the averaged burst, not from a single frame." A
    single frame's noise is in every reference pixel, MHC amplifies noise and bilinear
    suppresses it, so a single-frame reference can rank them backwards.

    Steps: load and align the burst on its G1 plane, average all four Bayer planes, crop the
    alignment border, form the reference (R, (G1 + G2)/2, B), re-mosaic, demosaic both ways,
    score. The same is done for frame 0 alone, to show why a single-frame reference ranks MHC
    below bilinear (noise MHC amplifies counts as its error). The noise left in each reference
    is measured, and the noise-only MSE each method would show is predicted from its kernels
    (dm.expected_noise_mse), so the report can say how much of each MSE is reference noise.
    """
    data = announce(args, "Part 0")
    out_dir = args.output / "part0"
    out_dir.mkdir(parents=True, exist_ok=True)
    source = part0_source(args)
    lens, isos = source["lens"], source["isos"]
    avg = burst_average(source, args.black_level, args.saturation, args.recompute, align_interp(args))
    n = avg["n"]
    edge = bu.valid_margin(avg["shifts"])                  # reflected-border fill from the warps
    crop = (slice(None), slice(edge, -edge), slice(edge, -edge))
    as_rgb = lambda planes: bu.planes_to_rgb(planes[crop])
    reference = np.clip(as_rgb(avg["mean"]), 0, 1)
    single = np.clip(as_rgb(avg["first"]), 0, 1)

    # Noise left in each reference, per value, in linear light (all three channels pooled).
    sigma_avg, sigma_avg_mad = bu.half_split_sigma(as_rgb(avg["mean_even"]), as_rgb(avg["mean_odd"]),
                                                   avg["n_even"], avg["n_odd"])
    # Frame 0 minus the mean of all N (which includes frame 0): var = s^2 (1 - 1/N).
    s_std, s_mad = bu.std_and_mad_sigma(as_rgb(avg["first"]) - as_rgb(avg["mean"]))
    sigma_single, sigma_single_mad = (s * np.sqrt(n / (n - 1)) for s in (s_std, s_mad))
    span = args.saturation - args.black_level

    report.banner("PART", "0", f"demosaicing against the 2x2 reference from the averaged burst ({data})")
    shifts = np.hypot(*avg["shifts"].T)
    report.say(f"burst {source['where']}", indent=4, hang=4)
    report.say(f"camera {lens}, ISO {', '.join(map(str, isos))}", indent=4)
    report.key_values([
        ("frames averaged", f"{n}", f"half split {avg['n_even']} + {avg['n_odd']}"),
        ("largest shift", f"{shifts.max():.2f}", f"plane px (median {np.median(shifts[1:]):.2f})"),
        ("weakest phase-correlation peak", f"{np.nanmin(avg['responses']):.3f}",
         f"median {np.nanmedian(avg['responses']):.3f}; far below it = suspect"),
        ("alignment border cropped", f"{edge}", "plane px per side"),
        ("reference size", f"{reference.shape[1]} x {reference.shape[0]}", "px (W x H)"),
        ("noise std, averaged reference", f"{sigma_avg:.2e}",
         f"of full scale = {sigma_avg * span:.2f} DN (MAD {sigma_avg_mad * span:.2f} DN)"),
        ("noise std, single-frame reference", f"{sigma_single:.2e}",
         f"of full scale = {sigma_single * span:.2f} DN (MAD {sigma_single_mad * span:.2f} DN)"),
        ("single / averaged noise ratio", f"{sigma_single / sigma_avg:.2f}", f"expect sqrt(N) = {np.sqrt(n):.2f}")])
    report.say(f"Noise is a standard deviation per pixel value (R, G, B pooled), in linear light where "
               f"0 = black and 1 = saturation, so 1 = full scale = {span:.2f} DN "
               f"({args.saturation:g} - {args.black_level:g}).", indent=4)
    frame_table = pd.DataFrame({"file": avg["files"], "dx_plane_px": avg["shifts"][:, 0],
                                "dy_plane_px": avg["shifts"][:, 1], "phase_corr_peak": avg["responses"]})
    frame_csv = out_dir / "part0_frame_shifts.csv"
    frame_table.to_csv(frame_csv, index=False)

    tiles = tuple(args.tiles)
    # Review R3: does the 2x2 reference's half-pixel offset between R and B decide the ranking?
    # Two variants of the averaged reference: R and B moved to the block center (Fourier shift,
    # noise variance unchanged), and 2x2 box means (offset halved relative to the pixel, noise
    # halved, aliasing reduced). Neither is reported in results2.json.
    cosited, boxed = bu.cosite_reference(reference), dm.box_downsample(reference, 2)
    scores = {"averaged": score_demosaicers(reference, DEMOSAIC_MARGIN, tiles),
              "averaged, R/B co-sited": score_demosaicers(cosited, COSITE_MARGIN, tiles),
              "averaged, 2x2 box": score_demosaicers(boxed, DEMOSAIC_MARGIN, tiles),
              "single frame": score_demosaicers(single, DEMOSAIC_MARGIN, tiles)}
    kernels = {"Bilinear": dm.bilinear_full_kernels(), "Malvar-He-Cutler": dm.mhc_full_kernels()}
    sigmas = {"averaged": sigma_avg, "averaged, R/B co-sited": sigma_avg, "averaged, 2x2 box": sigma_avg / 2,
              "single frame": sigma_single}

    # One DataFrame holds every number of the deliverable; the console table, the LaTeX table and
    # the CSV are all views of it.
    records = []
    for ref_name, sc in scores.items():
        for method in ("Bilinear", "Malvar-He-Cutler"):
            p, s = sc[method]["psnr"], sc[method]["ssim"]
            records.append({"reference": ref_name, "method": method, "psnr_db": p["psnr"], "psnr_sd_db": p["sd"],
                            "ssim": s["ssim"], "ssim_sd": s["sd"], "mse": p["mse"],
                            "noise_share": dm.expected_noise_mse(kernels[method], sigmas[ref_name]) / p["mse"]})
        d, d_sd = sc["difference"]
        records.append({"reference": ref_name, "method": "MHC - bilinear", "psnr_db": d, "psnr_sd_db": d_sd})
    table = pd.DataFrame(records).assign(data=args.data, frames=n, iso=", ".join(map(str, isos)),
                                         reference_w=reference.shape[1], reference_h=reference.shape[0])
    scores_csv = out_dir / "part0_scores.csv"
    table.to_csv(scores_csv, index=False)

    report.banner("DELIVERABLE", "0", f"PSNR and SSIM vs. each reference ({data})")
    report.say(f"{DEMOSAIC_MARGIN}-px margin; +/- is the scene-sampling sd over {tiles[0]} x {tiles[1]} tiles "
               "(metrics.py).", indent=4)
    is_diff = table["method"] == "MHC - bilinear"
    rows, tex = [], [[] for _ in range(5)]
    for r, diff in zip(table.itertuples(index=False), is_diff):
        if diff:
            cells = [r.reference, r.method, report.pm(r.psnr_db, r.psnr_sd_db, 2, signed=True), "", ""]
            tcells = [r.reference, "MHC $-$ bilinear", lf.latex_pm(r.psnr_db, r.psnr_sd_db, 2, signed=True), "", ""]
        else:
            cells = [r.reference, r.method, report.pm(r.psnr_db, r.psnr_sd_db, 2), report.pm(r.ssim, r.ssim_sd, 4),
                     f"{100 * r.noise_share:.0f}%"]
            tcells = [r.reference, r.method, lf.latex_pm(r.psnr_db, r.psnr_sd_db, 2), lf.latex_pm(r.ssim, r.ssim_sd, 4),
                      f"{100 * r.noise_share:.0f}\\%"]
        rows.append(cells)
        for col, val in zip(tex, tcells):
            col.append(val)
        if diff:
            rows.append(None)
    report.table(["reference", "method", "PSNR [dB]", "SSIM", "noise share"], rows[:-1], left=(0, 1))
    report.say("noise share = noise-only MSE predicted from the method's kernels and the reference's "
               "measured noise (dm.expected_noise_mse) / measured MSE. Near 0%: the score measures "
               "interpolation error. Large: it measures noise.", indent=4)

    latex_file = out_dir / "part0_demosaic_psnr_ssim.txt"
    lf.generate_table(tex, ["Reference", "Method", "PSNR (dB)", "SSIM", "Noise share of MSE"],
                      caption=f"Demosaicing scored against the 2 $\\times$ 2 quarter-resolution reference "
                              f"({reference.shape[1]} $\\times$ {reference.shape[0]}, {data}), re-mosaicked, built "
                              f"either from the mean of {n} aligned frames (ISO {', '.join(map(str, isos))}) "
                              f"or from frame 0 alone. Two variants of the averaged reference test whether its "
                              f"half-pixel offset between R and B decides the ranking: R and B Fourier-shifted to "
                              f"the block center (co-sited, {COSITE_MARGIN}-px margin), and 2 $\\times$ 2 box "
                              f"means. Linear light, peak 1, all three channels, "
                              f"{DEMOSAIC_MARGIN}-px margin; MHC output not clipped. Uncertainties are "
                              f"the standard error over {tiles[0]} $\\times$ {tiles[1]} tiles (how much the "
                              f"number depends on scene content); the MHC $-$ bilinear difference is paired "
                              f"by tile. Noise share: noise-only MSE predicted from each method's kernels and "
                              f"the reference's measured noise, as a fraction of the measured MSE.",
                      output_path=str(latex_file), VERBOSE=False, align="llrrr", label="tab:part0_demosaic")
    print(f"    LaTeX for the report: {report.rel(latex_file)}")
    print(f"    scores (CSV): {report.rel(scores_csv)}")
    print(f"    per-frame shifts (CSV): {report.rel(frame_csv)}")

    row, col = dm.busiest_crop(reference, CROP_SIZE)
    fig = out_dir / "part0_crop_busiest.png"
    av = scores["averaged"]
    cf.plot_crop_comparison(reference, av["Bilinear"]["image"], av["Malvar-He-Cutler"]["image"], row, col,
                            CROP_SIZE, str(fig), f"Part 0: averaged-burst reference ({n} frames, {data})")
    print(f"    crop figure: {report.rel(fig)}")

    a_bil, a_mhc = av["Bilinear"], av["Malvar-He-Cutler"]
    # The demosaic_reference wording starts with the template's own example string
    # (misc/results2.template.json, Prof. McNames), then says which burst was used.
    return {
        "camera": lens,
        "project1_repository_url": PROJECT1_REPOSITORY_URL,
        "demosaic_reference": f"2x2 block quarter resolution of the averaged burst, re-mosaicked "
                              f"({n} aligned frames, ISO {', '.join(map(str, isos))}, {source['name']})",
        "demosaic_reference_frames_averaged": int(n),
        "n_demosaic_test_images": 1,
        "demosaic_psnr_bilinear_db": res.pair(round(a_bil["psnr"]["psnr"], 3), round(a_bil["psnr"]["sd"], 3)),
        "demosaic_psnr_mhc_db": res.pair(round(a_mhc["psnr"]["psnr"], 3), round(a_mhc["psnr"]["sd"], 3)),
        "demosaic_ssim_bilinear": res.pair(round(a_bil["ssim"]["ssim"], 5), round(a_bil["ssim"]["sd"], 5)),
        "demosaic_ssim_mhc": res.pair(round(a_mhc["ssim"]["ssim"], 5), round(a_mhc["ssim"]["sd"], 5)),
    }


# =============================================================================
# Calibration (full data only): dark frames, flat fields, photon transfer -> calibration/
# =============================================================================

def run_calibration(args):
    """Measure the Part A camera constants from images/ and write them to calibration/.

    Dark frames (DARK_FRAMES_DIR/ISO*): black level, read noise and fixed-pattern noise per
    channel, hot / stuck pixels (and warm ones, recorded but not corrected; calibration.hot_pixels).
    Flat fields (--linearity, the white flat-field pairs taken with the current Lightroom profile):
    per-channel lens shading, dead / bright pixels, and the photon transfer curve (Project 1's
    measure_ptc). Each product is independent: a missing folder or a failed fit is reported and the
    rest is still written. Committed outputs: calibration/dark_frames.csv, defect_pixels.csv,
    noise_model.csv, shading_rggb.npy/.json.
    """
    announce(args, "Calibration")
    if args.data != "full":
        print("  calibration reads images/; with --data sample the committed calibration/ is used as is")
        return {}
    out_dir = args.output / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    cal.CAL_DIR.mkdir(exist_ok=True)
    report.banner("CALIBRATION", "A", "dark frames, flat fields and photon transfer (current Lightroom profile)")

    dark_rows, defect_tables = [], []
    for folder in sorted(p for p in Path(args.dark_frames).iterdir() if p.is_dir()) if Path(args.dark_frames).exists() else []:
        paths = sorted(meta.get_image_paths(folder))
        if len(paths) < 2:
            continue
        check_lens(paths, args.expected_lens)
        stats = cal.dark_frame_statistics(paths)
        hot = cal.hot_pixels(stats).assign(source=f"dark ISO {stats['iso']}")
        counts = hot.groupby(["plane", "kind"]).size().unstack(fill_value=0).reindex(
            index=range(4), columns=["hot", "stuck", "warm"], fill_value=0)
        dark_rows.append(cal.black_and_read_noise(stats, hot).assign(
            hot_pixels=counts["hot"].to_numpy(), stuck_pixels=counts["stuck"].to_numpy(),
            warm_pixels=counts["warm"].to_numpy()))
        defect_tables.append(hot)
        n = counts.sum()
        print(f"  {report.rel(folder)}: {stats['n']} frames, ISO {stats['iso']}: {n['hot']} hot, {n['stuck']} stuck "
              f"(corrected); {n['warm']} warm (recorded, not corrected)")
    if not dark_rows:
        print(f"  WARNING: no dark frames under {report.rel(args.dark_frames)}; black level stays {args.black_level} DN")
    dark = pd.concat(dark_rows, ignore_index=True) if dark_rows else pd.DataFrame()

    flats = sorted(meta.get_image_paths(args.linearity)) if Path(args.linearity).exists() else []
    noise_rows = []
    if flats:
        check_lens(flats, args.expected_lens)
        iso = int(meta.raw_metadata(flats[0]).iso)
        black4, black_src = cal.black_levels({"dark": dark}, iso, args.black_level)
        flat, used = cal.flat_field_mean(flats, black4.reshape(4, 1, 1), args.saturation)
        maps = cal.shading_maps(flat)
        cal.save_shading(maps, {"factor": cal.SHADING_FACTOR, "full_plane_shape": list(flat.shape[1:]),
                                "source": report.rel(args.linearity), "files_used": used, "iso": iso,
                                "black": black_src})
        fd = cal.flat_defects(flat).assign(source="flat field")
        defect_tables.append(fd)
        ifig.shading_figure(maps, out_dir / "partA_shading_maps.png",
                            f"Lens shading per Bayer channel, {len(used)} flat fields, ISO {iso}")
        print(f"  {report.rel(args.linearity)}: {len(flats)} files, {len(used)} well-exposed flats -> shading; "
              f"{(fd.kind == 'dead').sum()} dead and {(fd.kind == 'bright').sum()} bright pixels")
        print(f"    corner / center: " + ", ".join(f"{n} {m[0, 0]:.2f}" for n, m in zip(bu.RGGB_PLANES, maps)))
        try:
            ptc = cal.photon_transfer(args.linearity, args.saturation, float(black4.mean()))
            noise_rows.append(ptc)
            r = ptc.iloc[0]
            print(f"    photon transfer (ISO {r.iso}, {r.n_pairs} pairs): K = {report.pm(r.K_dn_per_e, r.K_sd, 4)} DN/e-, "
                  f"read noise = {report.pm(r.read_e, r.read_sd_e, 2)} e-  (Project 1 at ISO 64: {P1_K_ISO64} DN/e-, {P1_READ_E} e-)")
        except (SystemExit, ValueError, KeyError) as e:
            print(f"    WARNING: photon transfer fit failed ({e}); flat fields still used for shading")
    else:
        print(f"  WARNING: no flat fields in {report.rel(args.linearity)}; lens shading will be skipped")

    defects = pd.concat(defect_tables, ignore_index=True) if defect_tables else pd.DataFrame(
        columns=["plane", "row", "col", "kind", "source"])
    if not dark.empty:
        dark.to_csv(cal.CAL_DIR / "dark_frames.csv", index=False)
    defects.to_csv(cal.CAL_DIR / "defect_pixels.csv", index=False)
    if noise_rows:
        pd.concat(noise_rows, ignore_index=True).to_csv(cal.CAL_DIR / "noise_model.csv", index=False)
    if not dark.empty:
        rows = [[f"{r.iso}", r.channel, f"{r.black_dn:.3f} ± {r.black_se_dn:.3f}",
                 f"{r.read_dn:.3f} ± {r.read_se_dn:.3f}", f"{r.fpn_dn:.2f}"] for r in dark.itertuples()]
        report.table(["ISO", "channel", "black [DN]", "read noise [DN]", "dark FPN [DN]"], rows, left=(1,))
        latex = out_dir / "partA_dark_frames.txt"
        lf.generate_table([[str(r.iso) for r in dark.itertuples()], list(dark.channel),
                           [lf.latex_pm(r.black_dn, r.black_se_dn, 3) for r in dark.itertuples()],
                           [lf.latex_pm(r.read_dn, r.read_se_dn, 3) for r in dark.itertuples()],
                           [f"{v:.2f}" for v in dark.fpn_dn]],
                          ["ISO", "Channel", "Black level (DN)", "Read noise (DN)", "Dark FPN (DN)"],
                          caption="Dark frames (lens capped, 1/10 s, current Lightroom profile): black level as the "
                                  "mean of per-pixel means, its standard error from the spread of the frame means "
                                  "(sd / sqrt(N)), read noise as the rms temporal "
                                  "sd of one frame (standard error from the spread of each frame's share of the "
                                  "variance), fixed-pattern noise as the spread of per-pixel means with the "
                                  "temporal part removed. Defective pixels excluded.",
                          output_path=str(latex), VERBOSE=False, align="llrrr", label="tab:partA_dark")
        print(f"    LaTeX: {report.rel(latex)}")
        if noise_rows:
            read_noise_cross_check(dark, pd.concat(noise_rows, ignore_index=True))
    print(f"  wrote {report.rel(cal.CAL_DIR)}/: dark_frames.csv, defect_pixels.csv ({len(defects)} rows)"
          f"{', noise_model.csv' if noise_rows else ''}{', shading_rggb.npy/.json' if flats else ''}")
    return {}


def read_noise_cross_check(dark, ptc):
    """Two independent read-noise measurements at the same ISO: the dark frames' temporal sd
    (rms over channels) and the photon-transfer intercept sqrt(c) of the flat-field pairs."""
    r = ptc.iloc[0]
    d = dark[dark["iso"] == r.iso]
    if d.empty:
        print(f"    read-noise cross-check: no dark frames at the photon-transfer ISO {r.iso}")
        return
    rms = float(np.sqrt(np.mean(d.read_dn.to_numpy(float) ** 2)))
    rms_se = float(np.sqrt(np.sum((d.read_dn * d.read_se_dn) ** 2)) / (len(d) * rms))
    ptc_dn, ptc_se = r.read_e * r.K_dn_per_e, r.read_sd_e * r.K_dn_per_e
    print(f"    read-noise cross-check, ISO {r.iso}: dark frames {report.pm(rms, rms_se, 3)} DN, "
          f"photon transfer sqrt(c) {report.pm(ptc_dn, ptc_se, 3)} DN ({100 * (rms / ptc_dn - 1):+.1f}%)")


# =============================================================================
# Noise vs. ISO (review R1): is K proportional to ISO, and is the raw noise white?
# =============================================================================

def noise_sources(args):
    """The bursts to sweep: the committed crop (sample), or every still-life set (full), by ISO."""
    if args.data == "sample":
        return [part0_source(args)]
    dirs = sorted(d for d in Path(args.still_life_bursts).iterdir() if d.is_dir()) \
        if Path(args.still_life_bursts).exists() else []
    if not dirs:
        raise SystemExit(f"no burst folders under {report.rel(args.still_life_bursts)}")
    return sorted((burst_source(d, args, crop=NOISE_ISO_CROP) for d in dirs), key=lambda s: s["isos"][0])


def k_anchor():
    """The conversion gain everything is scaled from: the flat-field photon transfer in
    calibration/noise_model.csv (unwarped flats, no scene), else Project 1's ISO 64 value.

    Returns (K, K_sd, iso, label).
    """
    noise = cal.load_calibration().get("noise")
    if noise is not None and len(noise):
        r = noise.iloc[0]
        return float(r.K_dn_per_e), float(r.K_sd), int(r.iso), f"flat-field PTC, ISO {int(r.iso)}"
    return P1_K_ISO64, P1_K_ISO64_SD, 64, "Project 1 PTC, ISO 64"


def burst_noise_row(source, args, anchor=None):
    """One burst -> one row of the sweep: leave-one-out K per pixel and from block means, the
    neighbor correlations of the scene-free difference, and the DNG's own noise model.

    K_expected = P1's ISO 64 K x ISO / 64 is what K would be if ISO were pure analog gain.
    K_analog = anchor K x (ISO / 2^BaselineExposure) / anchor ISO is what it is if the analog
    gain stops where BaselineExposure starts (review R1's finding; nx.analog_iso).
    """
    anchor = anchor or k_anchor()
    avg = bu.average_burst_planes(source["frames"](), align_interp(args))
    n, iso, edge = avg["n"], source["isos"][0], bu.valid_margin(avg["shifts"])
    crop = (slice(None), slice(edge, -edge), slice(edge, -edge))
    first = avg["first"][crop].astype(np.float64)
    loo = bu.leave_one_out_mean(avg["mean"][crop], first, n)
    span = args.saturation - args.black_level
    w = nx.noise_whiteness(first, loo, n, span)
    b = w["blocks"].set_index("k")
    vendor = nx.vendor_noise(source["paths"][0], span) if source.get("paths") else \
        {"K_vendor": None, "read_vendor_e": None, "baseline_ev": None}    # the sample has no DNG of the burst
    # Analog ISO only where the DNG's BaselineExposure was read (the sample has no DNG of the burst).
    iso_an = nx.analog_iso(iso, vendor["baseline_ev"]) if vendor["baseline_ev"] is not None else np.nan
    row = {"burst": source["name"], "iso": iso, "frames": n, "region_px": f"{first.shape[2] * 2} x {first.shape[1] * 2}",
           "K_expected": P1_K_ISO64 * iso / 64, "K_vendor": vendor["K_vendor"], "read_vendor_e": vendor["read_vendor_e"],
           "baseline_ev": vendor["baseline_ev"], "iso_analog": iso_an, "K_analog": anchor[0] * iso_an / anchor[2],
           "k_ref": w["k_ref"], "K_ratio_ref_to_1": w["k_ratio"],
           "frame0_gain_max_dev": float(np.max(np.abs(w["gains"] - 1)))}
    for k in b.index:
        row.update({f"K_{k}": b.loc[k, "K"], f"K_{k}_sd": b.loc[k, "K_sd"], f"read_e_{k}": b.loc[k, "read_e"]})
    row.update({"K_ref": b.loc[w["k_ref"], "K"], "K_ref_sd": b.loc[w["k_ref"], "K_sd"]})
    for (dr, dc), (rho, se, _) in w["rho"].items():
        row.update({f"rho_{dr}{dc}": rho, f"rho_{dr}{dc}_se": se})
    return row


def flat_whiteness_row(args):
    """Test 1 on the flat-field pairs of --linearity (nx.flat_pair_whiteness), or None with a note."""
    try:
        paths = sorted(p for p in Path(args.linearity).rglob("*") if p.is_file() and p.suffix.lower() == ".dng")
        iso = int(meta.raw_metadata(paths[0]).iso)
        black, _ = cal.black_levels(cal.load_calibration(), iso, args.black_level)
        return nx.flat_pair_whiteness(paths, black, args.saturation, crop=NOISE_ISO_CROP // 2)
    except (IndexError, ValueError, FileNotFoundError) as e:
        print(f"    flat-field whiteness skipped: {e}")
        return None


def run_noise_iso(args):
    """Review R1: the two cheap tests that separate filtered raw from ISO that isn't analog gain.

    Per burst (frame 0 against the mean of the other aligned frames, so the scene cancels):
      test 1, whiteness  neighbor correlations of d (0 for true raw) and K refitted from k x k
                         block means (noise_iso module docstring): equal K at every k = white;
                         K rising with k = smoothed raw, falling = sharpened raw.
      test 2, K vs. ISO  over every still-life burst, against P1's ISO 64 K scaled by ISO and
                         against the camera's own DNG NoiseProfile at that ISO.
    Reading: whiteness passes and K still falls below the ISO line -> ISO is not analog gain
    (check BaselineExposure); whiteness fails -> correct K by the block-mean value. The sample
    run has one ISO, so it can do test 1 only.
    """
    data = announce(args, "Noise vs. ISO")
    out_dir = args.output / "noise_iso"
    out_dir.mkdir(parents=True, exist_ok=True)
    report.banner("CHECK", "R1", f"conversion gain vs. ISO, and is the raw noise white? ({data})")
    rows, anchor = [], k_anchor()
    for source in noise_sources(args):
        print(f"  {source['where']}: ISO {source['isos'][0]}, {len(source['files'])} frames ...")
        rows.append(burst_noise_row(source, args, anchor))
    t = pd.DataFrame(rows)
    flat = flat_whiteness_row(args) if args.data == "full" else None
    t.to_csv(out_dir / "noise_iso.csv", index=False)
    ks = nx.BLOCKS

    report.say("Test 1, whiteness. Correlation of d = frame 0 - mean of the others between mosaic neighbors "
               "(0 for true raw; lag (0,1) and (1,0) are different colors, (0,2) and (2,0) the same color), "
               "and K refitted from k x k block means (equal at every k for white noise).", indent=4, hang=4)
    report.table(["ISO", "rho (0,1)", "rho (1,0)", "rho (1,1)", "rho (0,2)", "rho (2,0)", "|g0 - 1|"],
                 [[f"{r.iso}"] + [report.pm(getattr(r, f"rho_{l}"), getattr(r, f"rho_{l}_se"), 3)
                                  for l in ("01", "10", "11", "02", "20")] + [f"{r.frame0_gain_max_dev:.4f}"]
                  for r in t.itertuples()])
    report.say("|g0 - 1|: frame 0's brightness against the other frames (largest over the planes), removed "
               "before differencing. K_ref: the largest block with enough blocks to fit.", indent=4, hang=4)
    print()
    report.table(["ISO"] + [f"K_{k} [DN/e-]" for k in ks] + ["K_ref / K_1"],
                 [[f"{r.iso}"] + [report.pm(getattr(r, f"K_{k}"), getattr(r, f"K_{k}_sd"), 3) for k in ks]
                  + [f"{r.K_ratio_ref_to_1:.2f} (k {r.k_ref})"] for r in t.itertuples()])
    print()
    if flat is not None:
        print()
        report.say(f"The same test on {flat['n_pairs']} flat-field pairs, ISO {flat['iso']} (no scene, no resampling; "
                   f"signal {min(flat['signals']):.2f}-{max(flat['signals']):.2f} of full scale). Burst leftovers "
                   f"(alignment, light drift) can mimic smoothing; here they can't.", indent=4, hang=4)
        report.table(["flats"] + [f"rho {l}" for l in ("(0,1)", "(1,0)", "(1,1)", "(0,2)", "(2,0)")],
                     [[f"ISO {flat['iso']}"] + [report.pm(*flat["rho"][lag][:2], 3) for lag in nx.LAGS]])
        report.table(["flats"] + [f"K_{k} [DN/e-]" for k in ks] + ["K_ref / K_1"],
                     [[f"ISO {flat['iso']}"] + [report.pm(r.K, r.K_sd, 3) for r in flat["blocks"].itertuples()]
                      + [f"{flat['k_ratio']:.2f} (k {flat['k_ref']})"]])
    print()
    report.say(f"Test 2, K vs. ISO. ISO-scaled = P1's ISO 64 K ({P1_K_ISO64} DN/e-) x ISO / 64 (pure analog gain). "
               f"Analog ISO = ISO / 2^BaselineExposure, the EV the raw converter adds and the DN never see; "
               f"analog-scaled = {anchor[0]:.3f} DN/e- ({anchor[3]}) x analog ISO / {anchor[2]}. Vendor = the DNG's "
               "NoiseProfile S x span.", indent=4, hang=4)
    fmt = lambda v, d=3: "--" if v is None or pd.isna(v) else f"{v:.{d}f}"
    report.table(["ISO", "K_1", "K_ref", "ISO-scaled", "BaselineExp.", "analog ISO", "analog-scaled", "K_1 / an.", "vendor"],
                 [[f"{r.iso}", fmt(r.K_1), fmt(r.K_ref), fmt(r.K_expected), fmt(r.baseline_ev, 2),
                   fmt(r.iso_analog, 0), fmt(r.K_analog), fmt(r.K_1 / r.K_analog, 2), fmt(r.K_vendor)]
                  for r in t.itertuples()])

    latex = out_dir / "noise_iso.txt"
    lf.generate_table([[str(v) for v in t.iso], [lf.latex_pm(r.K_1, r.K_1_sd, 3) for r in t.itertuples()],
                       [str(v) for v in t.k_ref], [lf.latex_pm(r.K_ref, r.K_ref_sd, 3) for r in t.itertuples()]]
                      + [[fmt(v) for v in t.K_expected], [fmt(v, 0) for v in t.iso_analog],
                         [fmt(v) for v in t.K_analog], [fmt(v) for v in t.K_vendor],
                         [lf.latex_pm(r.rho_01, r.rho_01_se, 3) for r in t.itertuples()],
                         [lf.latex_pm(r.rho_02, r.rho_02_se, 3) for r in t.itertuples()], [fmt(v, 2) for v in t.baseline_ev]],
                      ["ISO", "$K_1$ (DN/e$^-$)", "$k$", "$K_k$ (DN/e$^-$)", "ISO-scaled P1", "Analog ISO",
                       "Analog-scaled", "DNG NoiseProfile",
                       r"$\rho_{0,1}$", r"$\rho_{0,2}$", "BaselineExposure (EV)"],
                      caption=f"Conversion gain per still-life burst ({data}). $K_1$: leave-one-out fit per pixel "
                              f"(frame 0, brightness-matched, vs. the mean of the other frames); $K_k$: the same fit on "
                              f"$k \\times k$ block means, equal to $K_1$ for white noise. ISO-scaled "
                              f"P1: {P1_K_ISO64} DN/e$^-$ at ISO 64 $\\times$ ISO/64. Analog ISO: ISO / $2^{{\\mathrm{{BaselineExposure}}}}$; "
                              f"analog-scaled: {anchor[0]:.3f} DN/e$^-$ ({anchor[3]}) $\\times$ analog ISO / {anchor[2]}. "
                              f"$\\rho$: correlation of the "
                              f"scene-free difference between mosaic neighbors one and two pixels apart. "
                              f"Uncertainties: fit standard errors; $1/\\sqrt{{\\text{{pairs}}}}$ for $\\rho$.",
                      output_path=str(latex), VERBOSE=False, align="rrrrrrrrrrr", label="tab:noise_iso")
    fig = out_dir / "noise_iso_K_vs_iso.png"
    ifig.k_vs_iso_figure(t, P1_K_ISO64, fig, f"Conversion gain vs. ISO ({data})")
    print(f"    LaTeX: {report.rel(latex)}; table (CSV): {report.rel(out_dir / 'noise_iso.csv')}; figure: {report.rel(fig)}")
    return {}


# =============================================================================
# Part A: the classical pipeline and its ablation
# =============================================================================

def still_life_calibration(args, calib, iso, origin, shape, full_shape):
    """The pipeline's constants for a region of the still life (cloudy daylight, Q13)."""
    black4, black_src = cal.black_levels(calib, iso, args.black_level)
    gains, gains_sd, n_g = cal.white_balance_gains(STILL_LIFE_LIGHTING)
    M, M_sd, n_m = cal.color_matrix(STILL_LIFE_LIGHTING)
    shading = None
    if "shading" in calib:
        info = calib["shading_info"]
        shading = cal.expand_shading(calib["shading"], full_shape or tuple(info["full_plane_shape"]), origin, shape)
    return {"black": black4, "black_source": black_src, "saturation": args.saturation,
            "defects": cal.local_defects(calib, origin, shape, iso), "shading": shading,
            "wb_gains": gains, "wb_gains_sd": gains_sd, "M": M, "M_sd": M_sd, "n_charts": (n_g, n_m),
            "A": cal.camera_to_srgb(M), "exposure": None,
            "sharpen": (isp.SHARPEN_SIGMA, isp.SHARPEN_AMOUNT)}


def clean_text(psnr_db):
    """The clean-input PSNR for a table: "identical" when the output equals the truth exactly
    (infinite PSNR: removing denoising from a clean input reproduces the truth pipeline)."""
    return "identical" if np.isinf(psnr_db) else f"{psnr_db:.1f}"


def short_change(text, width=30):
    """The ablation's description cut to fit the console table (the CSV and LaTeX keep it whole)."""
    return text if len(text) <= width else text[:width - 3].rstrip(" ,(") + "..."


def noise_fit(single, truth, n, floor):
    """The one noise-model recipe for every burst: slope a from the burst, floor b from the dark
    frames at the same ISO (cal.read_noise_floor). A burst of a lit scene can't resolve b (it
    is ~1% of the darkest bin's variance) and a free fit swings it negative; the dark frames
    measure it directly. Only where an ISO has no dark frames (the synthetic test samples)
    is b fitted freely, and the printout says so."""
    return bu.noise_model_from_burst(single, truth, n, b_fixed=floor["b"] if floor else None,
                                     b_sd=floor["b_sd"] if floor else 0.0)


def floor_note(fit, floor):
    """How b was obtained, for the console."""
    if floor:
        return f"(fixed; {floor['source']})"
    return "(FITTED: no dark frames at this ISO" + ("; < 0, the denoiser uses 0)" if fit["b"] < 0 else ")")


def read_text(floor, read_e, read_sd_e):
    """Read noise in electrons, or why it isn't one."""
    if np.isnan(read_e) or (not floor and read_sd_e > read_e):
        return "not resolved (no dark frames at this ISO)"
    return report.pm(read_e, read_sd_e, 2)


def truth_noise(avg, crop, first_lin, still_life_cal, args, margin):
    """Residual noise of the Part A truth, raw and after the pipeline, from a half split (review R4).

    The truth is the leave-one-out mean of n - 1 frames. Its two halves: the even frames
    without frame 0 (n_a = n_even - 1) and the odd frames (n_b = n_odd), independent of each
    other. With per-frame noise variance s^2, their difference has variance
    s^2 (1/n_a + 1/n_b) and the truth s^2 / (n_a + n_b), so
        var(truth) = var(half a - half b) / ((n_a + n_b)(1/n_a + 1/n_b))      (as half_split_sigma)
    Raw: bu.half_split_sigma on the planes, in DN. Display: each half through the truth pipeline
    (no denoising, the same exposure), MSE between them scaled the same way; the PSNR ceiling
    is 10 log10(1 / var(truth)), the best any row can score against this truth. First order:
    the pipeline is nonlinear (tone curve, clipping), so the two halves' noise does not add
    exactly. Uncertainty: the tile standard error of the halves' PSNR.

    Returns
    -------
    dict with raw_dn, display_rms, ceiling_db, ceiling_sd_db, n_a, n_b.
    """
    n_a, n_b = avg["n_even"] - 1, avg["n_odd"]
    if n_a < 1:
        raise ValueError("need at least three frames to split the leave-one-out truth in two")
    half_a = (avg["n_even"] * avg["mean_even"][crop] - first_lin) / n_a
    half_b = avg["mean_odd"][crop]
    scale = (n_a + n_b) * (1 / n_a + 1 / n_b)
    raw, _ = bu.half_split_sigma(half_a, half_b, n_a, n_b)
    order = isp.without(isp.BASELINE, "denoise")
    t_a = isp.run_pipeline(to_dn(half_a, args.black_level, args.saturation), still_life_cal, order)[0]
    t_b = isp.run_pipeline(to_dn(half_b, args.black_level, args.saturation), still_life_cal, order)[0]
    p = mt.psnr_with_uncertainty(t_a, t_b, 1.0, margin, tuple(args.tiles))
    return {"raw_dn": raw * (args.saturation - args.black_level), "display_rms": float(np.sqrt(p["mse"] / scale)),
            "ceiling_db": p["psnr"] + 10 * np.log10(scale), "ceiling_sd_db": p["sd"], "n_a": n_a, "n_b": n_b}


def to_dn(planes_linear, black_level, saturation):
    """Inverse of the linear conversion Part 0 used (one black level): DN = black + x (sat - black)."""
    return black_level + np.asarray(planes_linear, np.float64) * (saturation - black_level)


def run_part_a(args):
    """Part A: the classical pipeline on the still-life burst, its ablation, and one full frame.

    Ground truth and test input (both from the burst of Part 0, so nothing is simulated):
      truth   the correct pipeline WITHOUT denoising, run on the mean of the OTHER n - 1 aligned
              frames (leave-one-out, so its noise is independent of the test frame's)
      test    frame 0 alone, through the correct pipeline and through each ablation
    Every pipeline uses the same exposure (set once on the truth), so a brightness change caused
    by a stage counts as that stage's error. Scores: PSNR and SSIM of the display image against
    the truth, scene-sampling uncertainty over tiles; an ablation's cost is baseline PSNR minus
    its PSNR, paired by tile (positive = the correct order is better, as the template asks).
    Noise model for denoising: the slope a fitted from frame 0 against the leave-one-out mean
    (bu.noise_model_from_burst), no spatial assumption needed; the floor b from the dark frames
    at the burst's ISO (noise_fit).
    Then the same pipeline at full resolution on the committed detector frame, timed per stage.
    """
    data = announce(args, "Part A")
    out_dir = args.output / "partA"
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = cal.load_calibration()
    source = part0_source(args)
    avg = burst_average(source, args.black_level, args.saturation, args.recompute, align_interp(args))
    n, iso = avg["n"], source["isos"][0]
    edge = bu.valid_margin(avg["shifts"])
    crop = (slice(None), slice(edge, -edge), slice(edge, -edge))
    first_lin, mean_lin = avg["first"][crop].astype(np.float64), avg["mean"][crop]
    loo_lin = (n * mean_lin - first_lin) / (n - 1)
    shape = first_lin.shape[1:]
    origin = (source["origin"][0] + edge, source["origin"][1] + edge)
    full_shape = source["full_plane_shape"] or avg["mean"].shape[1:]
    still_life_cal = still_life_calibration(args, calib, iso, origin, shape, full_shape)

    # Frame 0's brightness differs from the others' (outdoor light drifts: 1.2% on the sample);
    # unmatched, (g - 1) x enters d and widens each signal bin's spread (noise_iso.frame_gains).
    g0 = nx.frame_gains(first_lin, loo_lin)
    span = args.saturation - args.black_level
    floor = cal.read_noise_floor(calib, iso, span)
    fit = noise_fit(first_lin / g0[:, None, None], loo_lin, n, floor)
    still_life_cal["noise"] = (fit["a"], max(fit["b"], 0.0))
    K, K_sd, read_e, read_sd_e = bu.electrons_from_model(fit, span)

    report.banner("PART", "A", f"classical pipeline and ablation ({data})")
    report.say(f"burst {source['where']}, ISO {iso}, {n} frames; region {shape[1] * 2} x {shape[0] * 2} px "
               f"at plane origin {origin}", indent=4, hang=4)
    missing = [k for k in ("shading", "defects", "dark") if k not in calib]
    if missing:
        report.say(f"WARNING: calibration/ has no {', '.join(missing)} yet; run `uv run python project2.py "
                   f"--data full --calibrate` (stages without calibration are skipped).", indent=4, hang=4)
    report.key_values([
        ("black level [DN]", " ".join(f"{b:.1f}" for b in still_life_cal["black"]), f"R G1 G2 B; {still_life_cal['black_source']}"),
        ("defective pixels in region", f"{len(still_life_cal['defects'])}", "calibration/defect_pixels.csv"),
        ("lens shading", "per channel" if still_life_cal["shading"] is not None else "SKIPPED", "calibration/shading_rggb"),
        ("white balance gains R G B", " ".join(f"{g:.3f}" for g in still_life_cal["wb_gains"]),
         f"{STILL_LIFE_LIGHTING}, {still_life_cal['n_charts'][0]} charts, sd " + " ".join(f"{v:.3f}" for v in still_life_cal["wb_gains_sd"])),
        ("color matrix", STILL_LIFE_LIGHTING, f"{still_life_cal['n_charts'][1]} chart matrices, max sd {still_life_cal['M_sd'].max():.3f}"),
        ("frame 0 brightness vs. others", " ".join(f"{g:.3f}" for g in g0), "R G1 G2 B; divided out"),
        ("noise model a", f"{fit['a']:.3e}", f"± {fit['a_sd']:.1e}  (var = a x + b, linear)"),
        ("noise model b", f"{fit['b']:.2e}", f"± {fit['b_sd']:.0e} " + floor_note(fit, floor)),
        ("read noise [DN]", f"{floor['read_dn']:.2f}" if floor else "--",
         (f"± {floor['read_se_dn']:.2f}; " if floor and np.isfinite(floor["read_se_dn"]) else "")
         + ("dark frames, rms of R G1 G2 B" if floor else "no dark frames at this ISO")),
        ("conversion gain K = a span", f"{K:.3f} ± {K_sd:.3f}",
         f"DN/e-; ISO-scaled P1 {P1_K_ISO64 * iso / 64:.3f}"),
        ("read noise", read_text(floor, read_e, read_sd_e), "e- = read [DN] / K")])
    ifig.noise_model_figure(fit["table"], fit, out_dir / "partA_noise_model.png",
                            f"Noise model from the burst (frame 0 vs. mean of the other {n - 1}), ISO {iso}")
    fit["table"].to_csv(out_dir / "partA_noise_model_bins.csv", index=False)

    truth_dn = to_dn(loo_lin, args.black_level, args.saturation)
    test_dn = to_dn(first_lin, args.black_level, args.saturation)
    truth, tinfo = isp.run_pipeline(truth_dn, still_life_cal, isp.without(isp.BASELINE, "denoise"))
    still_life_cal["exposure"] = tinfo["exposure"]
    base, binfo = isp.run_pipeline(test_dn, still_life_cal)
    m = ABLATION_MARGIN
    base_p = mt.psnr_with_uncertainty(base, truth, 1.0, m, tuple(args.tiles))
    base_s = mt.ssim_with_uncertainty(base, truth, 1.0, m, tuple(args.tiles))
    # Clean input (review R2): the leave-one-out mean has 1/(n - 1) of one frame's noise, so
    # the denoiser is told so; with the single-frame model it would over-smooth a clean image.
    a_fit, b_fit = still_life_cal["noise"]
    clean_cal = {**still_life_cal, "noise": (a_fit / (n - 1), b_fit / (n - 1))}
    clean = lambda order, method="mhc": dm.psnr(isp.run_pipeline(truth_dn, clean_cal, order, method)[0], truth, 1.0, m)
    tn = truth_noise(avg, crop, first_lin, still_life_cal, args, m)
    records = [{"stage": "correct pipeline", "change": "none (baseline)", "psnr_db": base_p["psnr"],
                "psnr_sd_db": base_p["sd"], "ssim": base_s["ssim"], "ssim_sd": base_s["sd"],
                "cost_db": 0.0, "cost_sd_db": 0.0, "clean_input_psnr_db": clean(isp.BASELINE)}]
    images = {"truth (n-1 frame mean, no denoise)": truth, "correct pipeline, one frame": base}
    for k, (stage, change, order, method) in enumerate(isp.ABLATIONS):
        img, _ = isp.run_pipeline(test_dn, still_life_cal, order, method)
        p = mt.psnr_with_uncertainty(img, truth, 1.0, m, tuple(args.tiles))
        s = mt.ssim_with_uncertainty(img, truth, 1.0, m, tuple(args.tiles))
        cost, cost_sd = mt.psnr_difference(base_p, p)
        records.append({"stage": stage, "change": change, "psnr_db": p["psnr"], "psnr_sd_db": p["sd"],
                        "ssim": s["ssim"], "ssim_sd": s["sd"], "cost_db": cost, "cost_sd_db": cost_sd,
                        "clean_input_psnr_db": clean(order, method)})
        images[f"{stage}: {change}"] = img
    table = pd.DataFrame(records).assign(data=args.data, iso=iso, frames=n, exposure=still_life_cal["exposure"],
                                         truth_noise_dn=tn["raw_dn"], truth_noise_display=tn["display_rms"],
                                         truth_ceiling_db=tn["ceiling_db"], truth_ceiling_sd_db=tn["ceiling_sd_db"])
    table.to_csv(out_dir / "partA_ablation.csv", index=False)

    report.banner("DELIVERABLE", "A", f"stage ablation: PSNR cost against the burst truth ({data})")
    report.say(f"Display sRGB, peak 1, {m}-px margin; +/- is the scene-sampling sd over "
               f"{args.tiles[0]} x {args.tiles[1]} tiles, costs paired by tile. Positive cost = the "
               f"correct pipeline is better. Rows 1-3 are the ones reported in results2.json.", indent=4)
    rows = [[f"{r.stage}", short_change(r.change, 26), report.pm(r.psnr_db, r.psnr_sd_db, 2), f"{r.ssim:.3f}",
             "" if i == 0 else report.pm(r.cost_db, r.cost_sd_db, 2, signed=True), clean_text(r.clean_input_psnr_db)]
            for i, r in enumerate(table.itertuples())]
    report.table(["stage", "change", "PSNR [dB]", "SSIM", "cost [dB]", "clean"], rows, left=(0, 1))
    report.say("clean = PSNR of the same pipeline run on the noise-free mean instead of one frame. High: "
               "the change matters only through noise. Low: it changes the image itself. The truth "
               "is the correct pipeline's own output, so changes to demosaicing and white balance are "
               "partly scored for differing from MHC / balance-first; Part 0 is the unbiased "
               "demosaicing comparison.", indent=4)
    report.key_values([
        ("truth's residual noise, raw", f"{tn['raw_dn']:.2f}", f"DN per pixel (mean of {n - 1} frames, half split)"),
        ("truth's residual noise, display", f"{tn['display_rms']:.4f}", "rms, display sRGB (0-1)"),
        ("PSNR ceiling set by the truth", report.pm(tn["ceiling_db"], tn["ceiling_sd_db"], 2),
         "dB: no row can score above this (first order)")])
    abl = table.iloc[1:]
    lec7 = abl[abl.change.str.startswith("removed (DN")].iloc[0]
    mhc = abl[abl.stage == "demosaicing"].iloc[0]
    report.say(f"Lecture 7's claim on this camera: skipping the black level costs "
               f"{report.pm(lec7.cost_db, lec7.cost_sd_db, 2)} dB; the whole bilinear -> MHC improvement is "
               f"{report.pm(mhc.cost_db, mhc.cost_sd_db, 2)} dB.", indent=4, hang=4)
    latex = out_dir / "partA_ablation.txt"
    lf.generate_table([list(table.stage), list(table.change),
                       [lf.latex_pm(r.psnr_db, r.psnr_sd_db, 2) for r in table.itertuples()],
                       [lf.latex_pm(r.ssim, r.ssim_sd, 4) for r in table.itertuples()],
                       ["---"] + [lf.latex_pm(r.cost_db, r.cost_sd_db, 2, signed=True) for r in abl.itertuples()],
                       [clean_text(v) for v in table.clean_input_psnr_db]],
                      ["Stage", "Change", "PSNR (dB)", "SSIM", "Cost (dB)", "Clean input (dB)"],
                      caption=f"Stage ablation on the still-life burst (ISO {iso}, {data}). Truth: the correct "
                              f"pipeline without denoising on the mean of {n - 1} aligned frames; test: one other "
                              f"frame. The truth's own noise ({tn['raw_dn']:.2f} DN raw, half split) caps any "
                              f"PSNR at {lf.latex_pm(tn['ceiling_db'], tn['ceiling_sd_db'], 2)} dB. Display sRGB, {m}-px margin, uncertainties the standard error over "
                              f"{args.tiles[0]} $\\times$ {args.tiles[1]} tiles; costs paired by tile, positive "
                              f"when the correct pipeline is better. Clean input: the same pipeline on the "
                              f"noise-free mean, which separates a change's effect on the image from its "
                              f"interaction with noise (the truth is the correct pipeline's own output, so "
                              f"demosaicing and white-balance changes are partly scored for differing from it).",
                      output_path=str(latex), VERBOSE=False, align="llrrrr", label="tab:partA_ablation")
    print(f"    LaTeX: {report.rel(latex)}")
    print(f"    table (CSV): {report.rel(out_dir / 'partA_ablation.csv')}")

    size = min(ABLATION_CROP, truth.shape[0] - 2 * m, truth.shape[1] - 2 * m)
    row, col = dm.busiest_crop(truth[m:-m, m:-m], size)
    fig = out_dir / "partA_ablation_crops.png"
    ifig.crop_grid(list(images.items()), row + m, col + m, size, fig,
                   f"Part A ablation, ISO {iso} ({data}); same crop, same exposure")
    for name, img in (("truth", truth), ("baseline", base)):
        ifig.save_display(img, out_dir / f"partA_still_life_{name}.jpg")
    print(f"    figures: {report.rel(fig)}, {report.rel(out_dir / 'partA_noise_model.png')}, "
          f"partA_still_life_truth.jpg / _baseline.jpg")

    times = full_frame_demo(args, calib, out_dir, data)
    entries = {}
    for k, r in enumerate(abl.head(3).itertuples(), start=1):
        entries[f"ablation_stage_{k}_name"] = r.stage
        entries[f"ablation_stage_{k}_change"] = r.change
        entries[f"ablation_stage_{k}_psnr_cost_db"] = res.pair(round(r.cost_db, 3), round(r.cost_sd_db, 3))
    return entries


def scene_lighting(stem):
    """A detector scene's lighting label from misc/detector_scenes.csv (STILL_LIFE_LIGHTING if unknown)."""
    scenes = pd.read_csv(SCENE_TABLE, dtype=str, keep_default_na=False).set_index("stem")
    label = scenes.loc[stem, "lighting"] if stem in scenes.index else ""
    return label if label in cal.LIGHTING_ROUNDS else STILL_LIFE_LIGHTING


def scene_calibration(args, calib, stem, planes, iso):
    """Pipeline constants for one full-frame photograph (no burst): Part A's full-frame run and Part C.

    Black level and defects of the nearest calibrated ISO, the full-frame shading map, white balance
    and color matrix of the scene's lighting label, and a noise model from the frame itself
    (dm.estimate_noise_model: each green site against its diagonal neighbors cancels the scene).

    Returns (cal dict for isp.run_pipeline, lighting label, noise-model dict).
    """
    lighting = scene_lighting(stem)
    black4, _ = cal.black_levels(calib, iso, args.black_level)
    shading = None
    if "shading" in calib:
        shading = cal.expand_shading(calib["shading"], tuple(calib["shading_info"]["full_plane_shape"]),
                                     (0, 0), planes.shape[1:])
    lin = isp.subtract_black(planes, black4, args.saturation)
    model = dm.estimate_noise_model(bu.planes_to_mosaic(lin))
    M, _, _ = cal.color_matrix(lighting)
    c = {"black": black4, "saturation": args.saturation, "defects": cal.local_defects(calib, (0, 0), planes.shape[1:], iso),
         "shading": shading, "wb_gains": cal.white_balance_gains(lighting)[0], "A": cal.camera_to_srgb(M),
         "noise": (model["a"], max(model["b"], 0.0)), "exposure": None,
         "sharpen": (isp.SHARPEN_SIGMA, isp.SHARPEN_AMOUNT)}
    return c, lighting, model


def full_frame_demo(args, calib, out_dir, data):
    """The correct pipeline on the committed detector frame at full resolution, timed per stage.

    White balance and color matrix come from that scene's lighting label in
    misc/detector_scenes.csv; the noise model from the frame itself (dm.estimate_noise_model,
    neighbors cancel the scene) because a single photograph has no burst.
    """
    raw = Path(args.sample_scene)
    if not raw.exists():
        print(f"    (no {report.rel(raw)}; full-frame run skipped)")
        return None
    planes, _ = bu.load_rggb_planes_dn(raw)
    iso = int(meta.raw_metadata(raw).iso)
    c, lighting, model = scene_calibration(args, calib, raw.stem, planes, iso)
    out, info = isp.run_pipeline(planes, c)
    name = f"partA_full_frame_{raw.stem}.jpg"
    ifig.save_display(out, out_dir / name)
    t = pd.DataFrame({"stage": list(info["times"]), "seconds": list(info["times"].values())})
    t["fraction"] = t.seconds / t.seconds.sum()
    t.to_csv(out_dir / f"partA_stage_times_{raw.stem}.csv", index=False)
    report.banner("PART", "A", f"full-resolution run: {raw.name} ({data})")
    report.say(f"{out.shape[1]} x {out.shape[0]} px, ISO {iso}, lighting {lighting!r} (misc/detector_scenes.csv); "
               f"noise model from the frame itself: a = {model['a']:.2e}, b = {model['b']:.2e}", indent=4, hang=4)
    report.table(["stage", "time [s]", "share"],
                 [[r.stage, f"{r.seconds:.2f}", f"{100 * r.fraction:.0f}%"] for r in t.itertuples()]
                 + [["total", f"{t.seconds.sum():.2f}", "100%"]], left=(0,))
    print(f"    image: {report.rel(out_dir / name)}; times: {report.rel(out_dir / f'partA_stage_times_{raw.stem}.csv')}")
    return t


# =============================================================================
# Part B: the learned denoiser against non-local means, on real burst pairs
# =============================================================================

def n2n_sources(args):
    """Where the Noise2Noise model trains: windows of real bursts that are never scored.

    Full data: at each training ISO (--train-isos, the supervised model's), two N2N_WINDOW windows
    level with the central test crop but left and right of it (N2N_COLS), so no training pixel is a
    test pixel. Sample: the committed crop is the only burst, so training uses its frames that are
    never scored, on the scored scene itself: a demonstration of the code path, not a fair comparison.

    Returns (list of source dicts, disjoint: bool).
    """
    if args.data == "sample":
        return [part0_source(args)], False
    dirs = sorted(d for d in Path(args.still_life_bursts).iterdir() if d.is_dir())
    row = (FULL_PLANE_SHAPE[0] - N2N_WINDOW) // 2
    test = ((FULL_PLANE_SHAPE[1] - PARTB_CROP) // 2, (FULL_PLANE_SHAPE[1] + PARTB_CROP) // 2)
    assert all(c + N2N_WINDOW <= test[0] or c >= test[1] for c in N2N_COLS), "N2N window overlaps the test crop"
    out = []
    for d in dirs:
        for col in N2N_COLS:
            s = burst_source(d, args, crop=N2N_WINDOW, at=(row, col))
            if s["isos"][0] in args.train_isos:
                out.append(s)
    return out, True


def train_n2n(args, levels, device, out_dir):
    """Train (or load) the Noise2Noise DnCNN: real noisy pairs (learned.n2n_pairs), no clean image.

    Same architecture, steps, batch, patch, optimizer and seed as the supervised model; each window
    is stabilized with its burst's noise model (levels, from the test crop of the same burst).
    Loaded from --n2n-model when it exists (unless --retrain); --data full also saves it there.

    Returns (net, meta dict) or (None, None) when no window yields a pair.
    """
    path = Path(args.n2n_model)
    if path.exists() and not args.retrain:
        net, meta_info = lrn.load_model(path)
        if meta_info.get("align", "bilinear") == args.align:
            report.say(f"Noise2Noise model: {report.rel(path)} (trained {meta_info['trained']})", indent=4)
            return net, meta_info
        report.say(f"Noise2Noise model {report.rel(path)} was trained on {meta_info.get('align', 'bilinear')}-shifted "
                   f"targets, not {args.align} (review R17): training again", indent=4, hang=4)
    sources, disjoint = n2n_sources(args)
    pairs, used = [], []
    for s in sources:
        lv = levels[levels.iso == s["isos"][0]]
        if lv.empty:
            continue
        stack, shifts, raw = bu.aligned_frames(s["frames"](), align_interp(args), keep_raw=True)
        e = bu.valid_margin(shifts) + ALIGN_EDGE
        p = lrn.n2n_pairs(stack[:, :, e:-e, e:-e], raw[:, :, e:-e, e:-e], shifts, lv.iloc[0].a, lv.iloc[0].b,
                          interpolation=align_interp(args))
        pairs += p
        used.append({"burst": s["name"], "iso": s["isos"][0], "origin": s["origin"], "pairs": len(p)})
        del stack, raw
    if not pairs:
        print("    Noise2Noise: no training pairs (too few frames beyond the scored ones); skipped")
        return None, None
    steps = args.train_steps if args.train_steps else (lrn.STEPS if args.data == "full" else SAMPLE_TRAIN_STEPS)
    report.say(f"Noise2Noise training on {device}: {len(pairs)} real frame pairs from {len(used)} window(s) "
               + ("disjoint from the test crop" if disjoint else "of the TEST scene (sample demo: not a fair comparison)")
               + f", {steps} steps x {lrn.BATCH} patches, no clean target", indent=4, hang=4)
    net, info = lrn.train(None, None, steps=steps, device=device, progress=report.progress_dots(steps),
                          sampler=lrn.make_pair_sampler(pairs))
    meta_info = {"depth": lrn.DEPTH, "channels": lrn.CHANNELS, "c_io": 4, "vst_unit": lrn.VST_UNIT,
                 "training": "Noise2Noise: frame i (as loaded) -> frame i+1 moved onto its grid",
                 "align": args.align,
                 "windows": used, "disjoint_from_test": disjoint, "n_frame_pairs": len(pairs),
                 "train_isos": sorted({u["iso"] for u in used}), "steps": steps, "batch": lrn.BATCH,
                 "patch": lrn.PATCH, "n_pairs": info["n_pairs"], "seconds": info["seconds"],
                 "device": info["device"], "data": args.data, "trained": time.strftime("%Y-%m-%d %H:%M")}
    lrn.save_model(net, out_dir / "partB_dncnn_n2n.pt", meta_info)
    if args.data == "full":
        path.parent.mkdir(parents=True, exist_ok=True)
        lrn.save_model(net, path, meta_info)
    pd.DataFrame({"step": np.arange(1, steps + 1), "loss": info["losses"]}).to_csv(
        out_dir / "partB_n2n_training_loss.csv", index=False)
    ifig.loss_figure(info["losses"], 1 / lrn.VST_UNIT ** 2, out_dir / "partB_n2n_training_loss.png",
                     f"Noise2Noise DnCNN training ({steps} steps, real noisy targets)")
    report.say(f"trained in {info['seconds'] / 60:.1f} min; final loss {info['losses'][-100:].mean():.2e}. With a noisy "
               f"target the loss cannot fall below the target's own noise variance (at most "
               f"{1 / lrn.VST_UNIT ** 2:.2e}" + (", less after its bilinear resampling" if args.align == "bilinear" else "")
               + f"), so it reads higher than the supervised "
               f"loss without meaning worse denoising.", indent=4, hang=4)
    return net, meta_info


def part_b_sources(args):
    """The bursts Part B scores: the committed crop (sample) or every still-life set (full),
    central PARTB_CROP plane pixels, sorted by ISO. Each comes with its plane origin."""
    if args.data == "sample":
        return [part0_source(args)]
    dirs = sorted(d for d in Path(args.still_life_bursts).iterdir() if d.is_dir()) \
        if Path(args.still_life_bursts).exists() else []
    if not dirs:
        raise SystemExit(f"no burst folders under {report.rel(args.still_life_bursts)}")
    out = []
    for d in dirs:
        s = burst_source(d, args, crop=PARTB_CROP)
        s["origin"] = ((FULL_PLANE_SHAPE[0] - PARTB_CROP) // 2, (FULL_PLANE_SHAPE[1] - PARTB_CROP) // 2)
        out.append(s)
    return sorted(out, key=lambda s: s["isos"][0])


def clean_training_images(args, calib):
    """Clean training scenes: the detector-folder raw frames at ISO <= CLEAN_MAX_ISO (full data),
    or the committed detector frame (sample). Never the still life, which is the test scene.

    Returns (list of (4, h, w) planes, DataFrame of what was used).
    """
    if args.data == "sample":
        paths = [Path(args.sample_scene)]
    else:
        scenes = pd.read_csv(SCENE_TABLE, dtype=str, keep_default_na=False)
        low = scenes[scenes["iso"].astype(float) <= lrn.CLEAN_MAX_ISO]
        paths = [Path(args.detector_scenes) / f for f in low["raw_file"]]
    cleans, rows = [], []
    for p in paths:
        planes, iso = lrn.clean_planes_from_raw(p, calib, args.saturation, args.black_level)
        cleans.append(planes)
        rows.append({"file": p.name, "iso": iso, "binned_shape": f"{planes.shape[2]} x {planes.shape[1]}"})
    return cleans, pd.DataFrame(rows)


def run_part_b(args):
    """Part B: train (or load) the 4-channel DnCNN; score it against NLM on held-out real pairs.

    Per still-life burst (one per ISO): align the frames; fit the noise model on one never-scored
    frame and score TEST_FRAMES others (lrn.burst_pairs: by default frame 0 fits and frames
    1..TEST_FRAMES are scored as loaded, the truth moved onto them; --no-shift-truth resamples
    the frames instead, review R1), each brightness-matched and denoised by NLM
    (isp.nlm_denoise_planes) and by the network (learned.learned_denoise_planes), both with that
    burst's model, against the aligned mean of the other frames. Scores: PSNR on the raw planes,
    and PSNR, SSIM and LPIPS of the display image (Part A's render: defects, shading, white
    balance, MHC, color, tone; no sharpening, which would score the sharpener). Uncertainty:
    the spread over the scored frames (repeats with independent noise) combined with the
    scene-sampling sd over tiles (the same scene in every repeat, so it does not shrink).
    Training: synthetic Poisson-Gaussian pairs at the TRAIN_ISOS bursts' fitted models, on clean
    scenes that are not the still life; or the committed model when one exists (sample runs).
    """
    data = announce(args, "Part B")
    out_dir = args.output / "partB"
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = cal.load_calibration()
    span = args.saturation - args.black_level
    device, checks = dn.pick_device()

    # ---- real bursts: aligned stacks, noise models, test pairs ----
    bursts, levels = [], []
    for source in part_b_sources(args):
        stack, shifts, raw = bu.aligned_frames(source["frames"](), align_interp(args), keep_raw=True)
        e = bu.valid_margin(shifts) + ALIGN_EDGE
        stack, raw = stack[:, :, e:-e, e:-e], raw[:, :, e:-e, e:-e]
        # Review R1: by default the truth is moved to each unwarped frame (--no-shift-truth: the
        # frames are resampled onto frame 0's grid instead, which quiets their noise).
        iso = source["isos"][0]
        floor = cal.read_noise_floor(calib, iso, span)
        bp = lrn.burst_pairs(stack, raw=raw, shifts=shifts, floor=floor, interpolation=align_interp(args)) \
            if args.shift_truth else lrn.burst_pairs(stack, floor=floor, interpolation=align_interp(args))
        del raw
        m = bp["model"]
        K, K_sd, read_e, read_sd = bu.electrons_from_model(m, span)        # with the a-b covariance (P1's formula)
        levels.append({"iso": iso, "a": m["a"], "a_sd": m["a_sd"], "b": max(m["b"], 0.0), "b_fit": m["b"],
                       "b_sd": m["b_sd"], "K_dn_per_e": K, "K_sd": K_sd, "read_e": read_e,
                       "read_sd_e": read_sd, "frames": bp["n"], "burst": source["name"],
                       "b_source": floor["source"] if floor else "fitted (no dark frames at this ISO)",
                       "read_dn": floor["read_dn"] if floor else np.nan,
                       "read_se_dn": floor["read_se_dn"] if floor else np.nan})
        origin = (source["origin"][0] + e, source["origin"][1] + e)
        bursts.append({"iso": iso, "source": source, "stack": stack, "bp": bp, "origin": origin,
                       "full_shape": source["full_plane_shape"] or FULL_PLANE_SHAPE})
    levels = pd.DataFrame(levels)
    levels.to_csv(out_dir / "partB_noise_levels.csv", index=False)

    report.banner("PART", "B", f"learned denoiser vs. non-local means ({data})")
    report.table(["ISO", "frames", "K [DN/e-]", "read [DN]", "read [e-]", "a", "b"],
                 [[f"{r.iso}", f"{r.frames}", report.pm(r.K_dn_per_e, r.K_sd, 3),
                   "fitted" if np.isnan(r.read_dn) else report.pm(r.read_dn, r.read_se_dn, 2)
                   if np.isfinite(r.read_se_dn) else f"{r.read_dn:.2f}",
                   "not resolved" if np.isnan(r.read_sd_e) or (np.isnan(r.read_dn) and r.read_sd_e > r.read_e)
                   else report.pm(r.read_e, r.read_sd_e, 2),
                   f"{r.a:.3e}", f"{r.b_fit:.2e}"] for r in levels.itertuples()], left=())
    report.say("b (the read-noise floor) from the dark frames at each burst's ISO; a fitted with b fixed "
               "(noise_fit). Read noise in e- = read [DN] / K, its error from both.", indent=4, hang=4)
    report.say("Noise model per burst: one never-scored frame against the mean of the others. "
               + (f"Frame 0, the only one never resampled; scored frames 1-{lrn.TEST_FRAMES} as loaded, with the mean "
                  "moved onto each (--no-shift-truth: the last frame and frames 0-3 resampled onto frame 0's grid, "
                  "which quiets their noise and reads K low)." if args.shift_truth else
                  f"The last frame, and scored frames 0-{lrn.TEST_FRAMES - 1}, resampled onto frame 0's grid "
                  "(--no-shift-truth), which quiets their noise and reads K low.")
               + (" Frames aligned and truths moved with an all-pass Fourier shift (no blur; --align bilinear "
                  "for the old construction, review R17)." if args.align == "fourier" else
                  " Bilinear alignment (--align bilinear): the truth is blurred, which favors smooth outputs "
                  "(review R17).")
               + " Above about ISO 430 the analog gain stops and K stops rising: the rest of the ISO is "
               "DNG BaselineExposure (review R1, --noise-iso).", indent=4, hang=4)

    # ---- the model: load the committed one, or train ----
    train_isos = [i for i in args.train_isos if i in set(levels.iso)] or list(levels.iso)
    model_path = Path(args.model)
    if model_path.exists() and not args.retrain:
        net, minfo = lrn.load_model(model_path)
        report.say(f"model: {report.rel(model_path)} (trained {minfo['trained']}; --retrain to train again)", indent=4)
    else:
        cleans, used = clean_training_images(args, calib)
        lv = levels[levels.iso.isin(train_isos)]
        steps = args.train_steps if args.train_steps else (lrn.STEPS if args.data == "full" else SAMPLE_TRAIN_STEPS)
        report.say(f"training on {device} ({', '.join(f'{k} {v}' for k, v in checks.items())}): {steps} steps x "
                   f"{lrn.BATCH} patches of {lrn.PATCH} x {lrn.PATCH} plane px, noise levels ISO "
                   f"{', '.join(map(str, lv.iso))}, {len(cleans)} clean scene(s) binned {lrn.CLEAN_BIN} x {lrn.CLEAN_BIN}",
                   indent=4, hang=4)
        net, info = lrn.train(cleans, lv, steps=steps, device=device, progress=report.progress_dots(steps))
        minfo = {"depth": lrn.DEPTH, "channels": lrn.CHANNELS, "c_io": 4, "vst_unit": lrn.VST_UNIT,
                 "train_isos": [int(i) for i in lv.iso], "train_a": list(lv.a), "train_b": list(lv.b),
                 "steps": steps, "batch": lrn.BATCH, "patch": lrn.PATCH, "n_pairs": info["n_pairs"],
                 "clean_sources": list(used.file), "clean_bin": lrn.CLEAN_BIN, "loss": "MSE, stabilized domain",
                 "seconds": info["seconds"], "progress_seconds": info["progress_seconds"],
                 "device": info["device"], "data": args.data,
                 "trained": time.strftime("%Y-%m-%d %H:%M")}
        lrn.save_model(net, out_dir / "partB_dncnn.pt", minfo)
        if args.data == "full":
            model_path.parent.mkdir(parents=True, exist_ok=True)
            lrn.save_model(net, model_path, minfo)
        used.to_csv(out_dir / "partB_clean_sources.csv", index=False)
        pd.DataFrame({"step": np.arange(1, steps + 1), "loss": info["losses"]}).to_csv(out_dir / "partB_training_loss.csv", index=False)
        ifig.loss_figure(info["losses"], 1 / lrn.VST_UNIT ** 2, out_dir / "partB_training_loss.png",
                         f"DnCNN training ({steps} steps, {info['seconds'] / 60:.1f} min on {info['device']})")
        report.say(f"trained in {info['seconds'] / 60:.1f} min ({info['progress_seconds']:.1f} s of it printing progress; "
                   f"{info['n_pairs'] / max(info['seconds'] - info['progress_seconds'], 1e-9):.0f} patches/s); "
                   f"final loss {info['losses'][-100:].mean():.2e} "
                   f"(input noise variance {1 / lrn.VST_UNIT ** 2:.2e}); saved {report.rel(out_dir / 'partB_dncnn.pt')}"
                   + (f" and {report.rel(model_path)}" if args.data == "full" else ""), indent=4, hang=4)
    n_params = dn.num_params(net)
    learned_fn = functools.partial(lrn.learned_denoise_planes, net=net, device=device)
    methods = [("NLM", isp.nlm_denoise_planes), ("DnCNN", learned_fn)]
    net_n2n = n2n_meta = None
    if args.n2n or Path(args.n2n_model).exists():                 # the ambition item: noisy real targets
        net_n2n, n2n_meta = train_n2n(args, levels, device, out_dir)
        if net_n2n is not None:
            methods.append(("N2N", functools.partial(lrn.learned_denoise_planes, net=net_n2n, device=device)))

    # ---- score every test pair ----
    render = ("defects", "shading", "wb", "demosaic", "color", "tone")
    tiles, m = tuple(args.tiles), PARTB_MARGIN
    records, keep = [], {}
    for b in bursts:
        lv = levels[levels.iso == b["iso"]].iloc[0]
        a_, b_ = lv.a, lv.b
        shape = b["stack"].shape[2:]
        sl_cal = still_life_calibration(args, calib, b["iso"], b["origin"], shape, b["full_shape"])
        for p in b["bp"]["pairs"]:
            outs, secs = {"noisy": p["noisy"]}, {}
            for name, fn in methods:
                t0 = time.perf_counter()              # learned_fn returns a NumPy array, so the GPU is synced
                outs[name] = fn(p["noisy"], a_, b_)
                secs[name] = time.perf_counter() - t0
            sl_cal["exposure"] = None
            truth_img, tinfo = isp.run_pipeline(p["truth"], sl_cal, render)
            sl_cal["exposure"] = tinfo["exposure"]
            raw_truth = np.moveaxis(p["truth"], 0, -1)
            lp_slices = lrn.lpips_slices(truth_img.shape, tiles, m)
            imgs, scores = {}, {}
            for name, planes in outs.items():
                img, _ = isp.run_pipeline(planes, sl_cal, render)
                imgs[name] = img
                raw = mt.psnr_with_uncertainty(np.moveaxis(planes, 0, -1), raw_truth, 1.0, m // 2, tiles)
                disp = mt.psnr_with_uncertainty(img, truth_img, 1.0, m, tiles)
                ss = mt.ssim_with_uncertainty(img, truth_img, 1.0, m, tiles)
                lp = lrn.lpips_tiles(img, truth_img, lp_slices, "cpu")
                verdict = lrn.detail_verdict(img[m:-m, m:-m], truth_img[m:-m, m:-m])
                scores[name] = disp
                records.append({"iso": b["iso"], "frame": p["frame"], "method": name, "seconds": secs.get(name),
                                "megapixels": planes[0].size * 4 / 1e6,
                                "raw_psnr_db": raw["psnr"], "raw_psnr_sd": raw["sd"],
                                "psnr_db": disp["psnr"], "psnr_sd": disp["sd"], "ssim": ss["ssim"], "ssim_sd": ss["sd"],
                                "lpips": None if lp is None else float(lp.mean()),
                                "lpips_sd": None if lp is None or lp.size < 2 else float(lp.std(ddof=1) / np.sqrt(lp.size)),
                                "detail_energy_ratio": verdict["energy_ratio"], "detail_kept": verdict["kept"],
                                "detail_verdict": verdict["verdict"]})
            d, d_sd = mt.psnr_difference(scores["DnCNN"], scores["NLM"])
            records.append({"iso": b["iso"], "frame": p["frame"], "method": "DnCNN - NLM", "psnr_db": d, "psnr_sd": d_sd})
            if "N2N" in scores:                              # Noise2Noise against the supervised model
                d, d_sd = mt.psnr_difference(scores["N2N"], scores["DnCNN"])
                records.append({"iso": b["iso"], "frame": p["frame"], "method": "N2N - DnCNN", "psnr_db": d, "psnr_sd": d_sd})
            if p is b["bp"]["pairs"][0]:                     # the first scored frame
                keep[b["iso"]] = {"imgs": imgs, "truth": truth_img}
    scores = pd.DataFrame(records)
    scores.to_csv(out_dir / "partB_scores.csv", index=False)
    runtime_summary(scores, device, out_dir)
    summary = summarize_pairs(scores)
    summary.to_csv(out_dir / "partB_summary.csv", index=False)

    report.banner("DELIVERABLE", "B", f"denoising on held-out real pairs, per ISO ({data})")
    report.say(f"Display sRGB (Part A render without sharpening), peak 1, {m}-px margin; raw = linear Bayer "
               f"planes. +/- combines the spread over {lrn.TEST_FRAMES} scored frames with the scene-sampling "
               f"sd over {tiles[0]} x {tiles[1]} tiles. LPIPS: lower is better, on tiles of at least "
               f"{lrn.LPIPS_TILE} px (learned.lpips_slices).", indent=4)
    rows, isos = [], list(summary.iso)
    for i, r in enumerate(summary.itertuples()):
        rows.append([f"{r.iso}", r.method, report.pm(r.raw_psnr_db, r.raw_psnr_unc, 2) if not np.isnan(r.raw_psnr_db) else "",
                     report.pm(r.psnr_db, r.psnr_unc, 2, signed=is_difference(r.method)),
                     "" if np.isnan(r.ssim) else report.pm(r.ssim, r.ssim_unc, 4),
                     "" if np.isnan(r.lpips) else report.pm(r.lpips, r.lpips_unc, 4)])
        if i + 1 == len(isos) or isos[i + 1] != r.iso:              # a rule between ISOs
            rows.append(None)
    report.table(["ISO", "method", "raw PSNR", "PSNR [dB]", "SSIM", "LPIPS"], rows[:-1], left=(1,))
    report.say(f"Training noise levels: ISO {', '.join(map(str, train_isos))}. Detail verdicts of the DnCNN "
               f"(high-pass energy of the output vs. the truth, learned.detail_verdict; fabricated, erased or "
               f"faithful): " + "; ".join(f"ISO {r.iso} {r.verdicts}" for r in summary.itertuples()
                                           if r.method == "DnCNN" and isinstance(r.verdicts, str) and r.verdicts)
               + ". All methods' verdicts are in partB_summary.csv.", indent=4, hang=4)

    latex = out_dir / "partB_denoise.txt"
    lf.generate_table([[str(r.iso) for r in summary.itertuples()], [r.method for r in summary.itertuples()],
                       ["" if np.isnan(r.raw_psnr_db) else lf.latex_pm(r.raw_psnr_db, r.raw_psnr_unc, 2) for r in summary.itertuples()],
                       [lf.latex_pm(r.psnr_db, r.psnr_unc, 2, signed=is_difference(r.method)) for r in summary.itertuples()],
                       ["" if np.isnan(r.ssim) else lf.latex_pm(r.ssim, r.ssim_unc, 4) for r in summary.itertuples()],
                       ["" if np.isnan(r.lpips) else lf.latex_pm(r.lpips, r.lpips_unc, 4) for r in summary.itertuples()]],
                      ["ISO", "Method", "Raw PSNR (dB)", "PSNR (dB)", "SSIM", "LPIPS"],
                      caption=f"Denoising on real held-out pairs ({data}): each of {lrn.TEST_FRAMES} frames per burst "
                              f"against the aligned mean of the burst's other frames. Raw: linear Bayer planes; "
                              f"PSNR, SSIM, LPIPS: display sRGB through the Part A render without sharpening. "
                              f"NLM and the DnCNN ({n_params} parameters, trained on synthetic Poisson-Gaussian "
                              f"noise at ISO {', '.join(map(str, train_isos))}) use the same per-burst noise model "
                              f"and variance-stabilized domain"
                              + (f"; N2N is the same network trained by Noise2Noise on {n2n_meta['n_frame_pairs']} real "
                                 f"frame pairs" + (" from windows disjoint from the test crop" if n2n_meta["disjoint_from_test"]
                                                   else " of the test scene (demonstration)") if n2n_meta else "")
                              + ". Uncertainties combine frame-to-frame spread with the scene-sampling sd over tiles.",
                      output_path=str(latex), VERBOSE=False, align="llrrrr", label="tab:partB_denoise")
    print(f"    LaTeX: {report.rel(latex)}; tables (CSV): {report.rel(out_dir / 'partB_scores.csv')}, partB_summary.csv")

    test_iso = max(keep) if keep else None
    if test_iso is not None:
        failure_figures(keep[test_iso], test_iso, out_dir, data)

    t = levels[levels.iso == test_iso].iloc[0]
    s = summary.set_index(["iso", "method"])
    stack = next(b for b in bursts if b["iso"] == test_iso)["stack"]
    ref_std, ref_mad = lrn.reference_residual_noise(stack, next(b for b in bursts if b["iso"] == test_iso)["bp"]["pairs"][0]["frame"])
    get = lambda method, col, unc: res.pair(round(float(s.loc[(test_iso, method), col]), 4), round(float(s.loc[(test_iso, method), unc]), 4))
    lp_ok = not np.isnan(s.loc[(test_iso, "NLM"), "lpips"])
    return {
        "denoise_reference": f"leave-one-out mean of the other {int(t.frames) - 1} aligned frames of a static scene "
                             f"({t.burst}, central {stack.shape[3] * 2} x {stack.shape[2] * 2} px)"
                             + (", shifted onto each unwarped test frame" if args.shift_truth else ""),
        "denoise_ground_truth_frames_averaged": int(t.frames) - 1,
        "denoise_reference_residual_noise_dn": res.pair(round(ref_std * span, 3), round(abs(ref_std - ref_mad) * span, 3)),
        "denoise_test_iso": int(test_iso),
        "n_denoise_test_pairs": int(lrn.TEST_FRAMES),
        "denoise_psnr_noisy_db": get("noisy", "psnr_db", "psnr_unc"),
        "denoise_classical_method": f"non-local means on the Bayer planes after a variance-stabilizing transform "
                                    f"(OpenCV, h = {isp.NLM_H} noise sd)",
        "denoise_psnr_classical_db": get("NLM", "psnr_db", "psnr_unc"),
        "denoise_ssim_classical": get("NLM", "ssim", "ssim_unc"),
        "denoise_psnr_learned_db": get("DnCNN", "psnr_db", "psnr_unc"),
        "denoise_ssim_learned": get("DnCNN", "ssim", "ssim_unc"),
        "perceptual_metric_name": "LPIPS (AlexNet, torchmetrics), per tile" if lp_ok else None,
        "perceptual_classical": get("NLM", "lpips", "lpips_unc") if lp_ok else None,
        "perceptual_learned": get("DnCNN", "lpips", "lpips_unc") if lp_ok else None,
        "learned_model_architecture": f"DnCNN, {lrn.DEPTH} conv layers (3 x 3), {lrn.CHANNELS} channels, residual; "
                                      f"4 Bayer planes in/out, variance-stabilized input",
        "learned_model_parameters": int(n_params),
        "training_pairs_source": f"synthetic: Poisson-Gaussian noise from the per-ISO burst noise model on "
                                 f"{len(minfo['clean_sources'])} raw scene(s) that are not the test scene, "
                                 f"binned {minfo['clean_bin']} x {minfo['clean_bin']}",
        "n_training_pairs": int(minfo["n_pairs"]),
        "training_noise_levels_iso": [int(i) for i in minfo["train_isos"]],
        "training_loss": "mean squared error in the variance-stabilized domain",
        "conversion_gain_used_dn_per_e": res.pair(round(float(t.K_dn_per_e), 4), round(float(t.K_sd), 4)),
        "read_noise_used_e": res.pair(round(float(t.read_e), 3), round(float(t.read_sd_e), 3))
        if t.read_sd_e is not None and not np.isnan(t.read_sd_e) else None,
    }


def runtime_summary(scores, device, out_dir):
    """Time per call of each denoiser on the scored crops, and the run's peak memory.

    Times are wall-clock around one call on one test crop (stabilize, denoise, invert; for the
    DnCNN the transfer to and from the device too). The first DnCNN call also pays one-time
    setup (kernel selection, device warm-up), so it is reported apart and left out of the
    median. Memory: the process's peak resident set (everything Part B held, not one call) and,
    on a GPU, what PyTorch's allocator holds. Part C measures the exported model's latency.
    """
    rows = []
    for method in ("NLM", "DnCNN", "N2N"):
        t = pd.to_numeric(scores.loc[scores.method == method, "seconds"], errors="coerce").dropna().to_numpy()
        if t.size:
            rest = t[1:] if t.size > 1 else t
            mpx = float(scores.loc[scores.method == method, "megapixels"].iloc[0])
            rows.append({"method": method, "calls": int(t.size), "first_ms": 1e3 * t[0],
                         "median_ms": 1e3 * np.median(rest), "spread_ms": 1e3 * (np.percentile(rest, 75) - np.percentile(rest, 25)),
                         "megapixels": mpx, "ms_per_megapixel": 1e3 * np.median(rest) / mpx, "device": "cpu" if method == "NLM" else device})
    rt = pd.DataFrame(rows)
    rt.to_csv(out_dir / "partB_runtime.csv", index=False)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)  # bytes on macOS, KB on Linux
    gpu = (torch.mps.driver_allocated_memory() / 1e6 if device == "mps" else
           torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else None)
    report.table(["denoiser", "device", "first [ms]", "median [ms]", "IQR [ms]", "ms / Mpx"],
                 [[r.method, r.device, f"{r.first_ms:.0f}", f"{r.median_ms:.0f}", f"{r.spread_ms:.0f}",
                   f"{r.ms_per_megapixel:.0f}"] for r in rt.itertuples()], left=(0, 1))
    report.say(f"Per call on a {rt.megapixels.iloc[0]:.2f} Mpx crop; median and IQR leave out the first call. "
               f"Peak memory of the run: {peak:.0f} MB resident" + (f", {gpu:.0f} MB on the {device} device" if gpu else "")
               + f". Table: {report.rel(out_dir / 'partB_runtime.csv')}", indent=4, hang=4)


def is_difference(method):
    """True for the paired-difference rows of the Part B tables ("DnCNN - NLM", "N2N - DnCNN")."""
    return " - " in method


def summarize_pairs(scores):
    """Per ISO and method: the mean over scored frames, with uncertainty
    sqrt(se_frames^2 + mean tile sd^2): the frame-to-frame spread shrinks with more frames, the
    scene-sampling part does not (every frame shows the same scene).
    Also lists the detail verdicts seen (e.g. "faithful x3, erased x1")."""
    rows = []
    for (iso, method), g in scores.groupby(["iso", "method"], sort=True):
        row = {"iso": iso, "method": method, "frames": len(g)}
        for col, sd in (("raw_psnr_db", "raw_psnr_sd"), ("psnr_db", "psnr_sd"), ("ssim", "ssim_sd"), ("lpips", "lpips_sd")):
            v = pd.to_numeric(g[col], errors="coerce").dropna()
            t = pd.to_numeric(g[sd], errors="coerce").dropna()
            if v.empty:
                row[col], row[col.replace("_db", "") + "_unc"] = np.nan, np.nan
                continue
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            row[col] = float(v.mean())
            row[col.replace("_db", "") + "_unc"] = float(np.hypot(se, t.mean() if len(t) else 0.0))
        verdicts = g["detail_verdict"].dropna().value_counts() if "detail_verdict" in g else pd.Series(dtype=int)
        row["verdicts"] = ", ".join(f"{k} x{v}" for k, v in verdicts.items())
        rows.append(row)
    order = {"noisy": 0, "NLM": 1, "DnCNN": 2, "N2N": 3, "DnCNN - NLM": 4, "N2N - DnCNN": 5}
    out = pd.DataFrame(rows)
    return out.sort_values(["iso", "method"], key=lambda c: c.map(order) if c.name == "method" else c).reset_index(drop=True)


def failure_figures(kept, iso, out_dir, data):
    """Two crops at the test ISO: where the DnCNN loses most to NLM, and where it wins most.

    Each shows noisy / NLM / DnCNN / truth and the DnCNN's error x4, with the detail verdict of
    the DnCNN in that crop (learned.detail_verdict): "fabricated" = more fine structure than the
    truth that is not the truth's; "erased" = less. That is how the crop is classified, not by eye.
    """
    imgs, truth = kept["imgs"], kept["truth"]
    size = min(PARTB_CROP_FIG, truth.shape[0] - 2 * PARTB_MARGIN, truth.shape[1] - 2 * PARTB_MARGIN)
    inner = (slice(PARTB_MARGIN, -PARTB_MARGIN), slice(PARTB_MARGIN, -PARTB_MARGIN))
    err = {k: v[inner] - truth[inner] for k, v in imgs.items()}
    for tag, (a_, b_) in (("loses", ("DnCNN", "NLM")), ("wins", ("NLM", "DnCNN"))):
        r, c = lrn.worst_window(err[a_], err[b_], size)
        r, c = r + PARTB_MARGIN, c + PARTB_MARGIN
        sl = (slice(r, r + size), slice(c, c + size))
        v = lrn.detail_verdict(imgs["DnCNN"][sl], truth[sl])
        diff = np.clip(0.5 + 4 * (imgs["DnCNN"] - truth), 0, 1)
        panels = [("noisy frame", imgs["noisy"]), ("NLM", imgs["NLM"]), ("DnCNN", imgs["DnCNN"]),
                  ("truth (mean of the other frames)", truth), ("DnCNN - truth, x4 (gray = 0)", diff)]
        fig = out_dir / f"partB_crop_dncnn_{tag}.png"
        ifig.crop_grid(panels, r, c, size, fig,
                       f"Part B, ISO {iso} ({data}): where the DnCNN {tag} most against NLM. DnCNN detail: "
                       f"{v['verdict']} (energy x{v['energy_ratio']:.2f}, correlation with truth {v['kept']:.2f})", ncols=5)
        print(f"    crop where the DnCNN {tag}: {report.rel(fig)}; detail {v['verdict']} "
              f"(high-pass energy x{v['energy_ratio']:.2f} of the truth's, correlation {v['kept']:.2f})")


# =============================================================================
# Part C: deployment (ONNX latency, end-to-end time) and what a machine needs (detector)
# =============================================================================

DETECTOR_VERSIONS = ("phone JPEG", "my ISP", "raw minimal", "no sharpening", "no tone curve", "no color matrix",
                     "no denoising")
STAGE_REMOVED = {"no sharpening": "sharpening", "no tone curve": "sRGB tone curve",
                 "no color matrix": "color matrix", "no denoising": "denoising"}


def learned_stage_latency(args, net, planes_lin, a, b, device, out_dir):
    """Export the Part B DnCNN to ONNX and time it on one full frame's four planes.

    Input: the frame's stabilized planes (learned.stabilize), the exact tensor the network sees in the
    pipeline. CPU: onnxruntime (ox.time_session). GPU: the same trained network in PyTorch on MPS or CUDA
    (ox.time_torch, synchronized), because onnxruntime has no Apple-GPU provider of its own; onnxruntime's
    CoreML provider is also timed when this onnxruntime has it. Every timing discards its first run.
    The export is checked against PyTorch on a 256 x 256 crop (float32 rounding, ox.compare_with_pytorch).

    Returns (DataFrame of timings, dict of export facts).
    """
    u = lrn.stabilize(planes_lin, a, b)[0]
    onnx_path = out_dir / "partC_dncnn_bayer_vst.onnx"
    desc = ox.export_denoiser(net, str(onnx_path), example_hw=(64, 64))
    if args.data == "full":
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_path, MODEL_PATH.with_suffix(".onnx"))
    session = ox.load_session(str(onnx_path))
    cmp = ox.compare_with_pytorch(net, session, u[:, :256, :256])
    rows = []
    secs, warm = ox.time_session(session, u, runs=args.latency_runs, warmup=1)
    rows.append({"engine": "onnxruntime", "device": "cpu", "provider": session.get_providers()[0],
                 "mean_ms": 1e3 * secs.mean(), "sd_ms": 1e3 * secs.std(ddof=1), "first_ms": 1e3 * warm[0], "runs": len(secs)})
    if ox.ort is not None and "CoreMLExecutionProvider" in ox.ort.get_available_providers():
        try:
            cm = ox.load_session(str(onnx_path), providers=("CoreMLExecutionProvider", "CPUExecutionProvider"))
            secs, warm = ox.time_session(cm, u, runs=args.latency_runs, warmup=1)
            rows.append({"engine": "onnxruntime", "device": "coreml", "provider": cm.get_providers()[0],
                         "mean_ms": 1e3 * secs.mean(), "sd_ms": 1e3 * secs.std(ddof=1), "first_ms": 1e3 * warm[0],
                         "runs": len(secs)})
        except Exception as err:                                      # the provider is optional
            print(f"    onnxruntime CoreML provider unavailable for this model ({type(err).__name__}); skipped")
    if device != "cpu":
        secs, warm = ox.time_torch(net, u, device, runs=args.latency_runs, warmup=1)
        rows.append({"engine": "pytorch", "device": device, "provider": ox.gpu_name(device),
                     "mean_ms": 1e3 * secs.mean(), "sd_ms": 1e3 * secs.std(ddof=1), "first_ms": 1e3 * warm[0],
                     "runs": len(secs)})
    lat = pd.DataFrame(rows)
    lat.to_csv(out_dir / "partC_learned_latency.csv", index=False)
    return lat, {"onnx": desc, "compare": cmp, "shape": u.shape, "path": onnx_path,
                 "hardware": ox.hardware_description(session)}


def detector_versions(planes, c, k_long=det.DETECT_LONG_SIDE):
    """Every version of one scene that the detector sees (except the phone's), shrunk, plus stage times.

    The expensive part (black level through demosaicing) runs twice, with and without the denoiser; the
    display stages are then applied to those two linear images in every combination, with the exposure
    of the full pipeline shared, so a version differs from "my ISP" only by the stage it leaves out.
    "raw minimal" is the assignment's minimal path: black level, shading, white balance, demosaic and
    nothing else (linear, clipped to [0, 1], no exposure). The times of the full pipeline are kept per
    stage (end-to-end latency). Each version is shrunk as soon as it exists, so only two full-resolution
    linear images are held at once.

    Returns (dict version -> (h, w, 3) image, dict stage -> seconds).
    """
    linear_stages = ("black", "defects", "shading", "wb", "denoise", "demosaic")
    _, info = isp.run_pipeline(planes, c, linear_stages, keep=True)
    lin, times = info["stages"]["demosaic"], dict(info["times"])
    del info
    _, info = isp.run_pipeline(planes, c, isp.without(linear_stages, "denoise"), keep=True)
    lin_raw = info["stages"]["demosaic"]
    del info
    sigma, amount = c["sharpen"]
    t0 = time.perf_counter()
    col = isp.color_correct(lin, c["A"])
    times["color"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    e = isp.exposure_for(col)
    tone = isp.tone_curve(col, e)
    times["tone"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mine = isp.unsharp(tone, sigma, amount)
    times["sharpen"] = time.perf_counter() - t0
    out = {"my ISP": det.shrink(mine, k_long), "no sharpening": det.shrink(tone, k_long),
           "no tone curve": det.shrink(np.clip(col * e, 0, 1), k_long)}
    del mine, tone, col
    out["no color matrix"] = det.shrink(isp.unsharp(isp.tone_curve(lin, e), sigma, amount), k_long)
    del lin
    out["no denoising"] = det.shrink(isp.unsharp(isp.tone_curve(isp.color_correct(lin_raw, c["A"]), e), sigma, amount), k_long)
    out["raw minimal"] = det.shrink(np.clip(lin_raw, 0, 1), k_long)
    return out, times


def detector_scene_list(args):
    """(stem, raw path, jpeg path, iso, objects, hard) of every scene to run: the scene table's `use = y`
    rows (full data) or the committed detector frame (sample)."""
    table = pd.read_csv(SCENE_TABLE, dtype=str, keep_default_na=False).set_index("stem")
    if args.data == "sample":
        raws = [Path(args.sample_scene)] if Path(args.sample_scene).exists() else []
    else:
        used = table[table["use"] == "y"]
        raws = [Path(args.detector_scenes) / f for f in used["raw_file"]]
    out = []
    for raw in raws:
        row = table.loc[raw.stem] if raw.stem in table.index else {"objects": "", "hard": ""}
        out.append({"stem": raw.stem, "raw": raw, "jpeg": sd.find_jpeg(raw), "objects": row["objects"], "hard": row["hard"]})
    return out


def run_part_c(args):
    """Part C: the learned stage deployed through ONNX, the whole pipeline's time, and the detector.

    1. Latency: the Part B model exported to ONNX and timed on one full frame's planes (CPU via
       onnxruntime; GPU via PyTorch on MPS or CUDA), mean and sd over repeated runs, first run discarded.
    2. Per detector scene (full resolution): my pipeline (Part A order; the denoiser is the Part B DnCNN,
       or NLM with --partc-denoiser nlm), timed per stage; the versions of detector_versions; the phone's
       JPEG. Every version is detected at one fixed threshold. Results are saved after every scene and
       reused on a rerun (--recompute to redo), so an interrupted run loses at most one scene.
    3. Summary per version: detections, mean confidence, agreement with the phone JPEG, hand-labeled
       classes found; and per display stage, whether removing it helps or hurts the detector (paired over
       scenes).
    """
    announce(args, "Part C")
    data = "committed full frame" if args.data == "sample" else "full frames"     # Part C never uses the crop
    out_dir = args.output / "partC"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    calib = cal.load_calibration()
    device, checks = dn.pick_device()
    scenes = detector_scene_list(args)
    if not scenes:
        print(f"  no detector scenes found (sample: {report.rel(args.sample_scene)}); Part C skipped")
        return {}

    # ---- the learned stage: model, ONNX export, latency on one full frame ----
    net, c_denoiser = None, None
    if Path(args.model).exists():
        net, _ = lrn.load_model(args.model)
    else:
        print(f"  {report.rel(args.model)} not found: run Part B first; the pipeline uses NLM and the learned "
              "stage is not timed")
    first = scenes[0]
    planes0, _ = bu.load_rggb_planes_dn(first["raw"])
    iso0 = int(meta.raw_metadata(first["raw"]).iso)
    c0, _, model0 = scene_calibration(args, calib, first["stem"], planes0, iso0)
    entries = {}
    report.banner("PART", "C", f"deployment: the learned stage through ONNX ({data})")
    if net is not None:
        lin0 = isp.subtract_black(planes0, c0["black"], args.saturation)
        lat, info = learned_stage_latency(args, net, lin0, model0["a"], max(model0["b"], 0.0), device, out_dir)
        cmpr, o = info["compare"], info["onnx"]
        _, h, w = info["shape"]
        report.say(f"exported {report.rel(info['path'])}: opset {o['opset']}, {o['nodes']} nodes, {o['size_kb']:.0f} KB, "
                   f"input {o['input'][1]}; max |onnxruntime - PyTorch| = {cmpr['ort_vs_torch32']:.1e} on a "
                   f"256 x 256 crop (float32's own rounding there: {cmpr['torch32_vs_torch64']:.1e})", indent=4, hang=4)
        report.table(["engine", "device", "mean [ms]", "sd [ms]", "first [ms]", "runs"],
                     [[r.engine, r.device, f"{r.mean_ms:.1f}", f"{r.sd_ms:.1f}", f"{r.first_ms:.1f}", f"{r.runs}"]
                      for r in lat.itertuples()], left=(0, 1))
        hw = info["hardware"]
        report.say(f"Input: 4 Bayer planes of {w} x {h} (a {2 * w} x {2 * h} px frame, {first['stem']}); first run "
                   f"discarded. CPU: {hw['cpu']}, {hw['logical_cores']} logical cores, onnxruntime {hw['onnxruntime']}.",
                   indent=4, hang=4)
        cpu = lat[lat.device == "cpu"].iloc[0]
        gpu = lat[lat.engine == "pytorch"]
        entries.update({"export_format": "ONNX", "latency_image_size_px": [int(2 * w), int(2 * h)],
                        "latency_learned_stage_cpu_ms": res.pair(round(cpu.mean_ms, 2), round(cpu.sd_ms, 2)),
                        "latency_learned_stage_gpu_ms": res.pair(round(gpu.iloc[0].mean_ms, 2), round(gpu.iloc[0].sd_ms, 2))
                        if len(gpu) else None,
                        "gpu_device": gpu.iloc[0].provider if len(gpu) else None})
        if args.partc_denoiser == "dncnn":
            c_denoiser = functools.partial(lrn.learned_denoise_planes, net=net, device=device)
    denoiser_name = "DnCNN (Part B)" if net is not None and args.partc_denoiser == "dncnn" else "NLM (Part A)"
    del planes0

    # ---- every scene: pipeline versions, timing, detections (saved per scene) ----
    det_csv, info_csv = out_dir / "partC_detections.csv", out_dir / "partC_scenes.csv"
    old_det = pd.read_csv(det_csv) if det_csv.exists() and not args.recompute else pd.DataFrame(columns=["scene"])
    old_info = pd.read_csv(info_csv) if info_csv.exists() and not args.recompute else pd.DataFrame(columns=["scene"])
    detector, cats = det.load_detector(device)
    report.banner("PART", "C", f"{len(scenes)} detector scene(s), {denoiser_name} in my pipeline, threshold "
                               f"{args.det_threshold} ({data})")
    all_det, all_info = [], []
    for s in scenes:
        cached = old_info[(old_info.scene == s["stem"])]
        cached_det = old_det[old_det.scene == s["stem"]]
        if len(cached) and cached.iloc[0].get("denoiser") == denoiser_name and \
                float(cached.iloc[0].get("threshold", -1)) == args.det_threshold and \
                cached.iloc[0].get("alignment") == det.ALIGN_METHOD and \
                cached.iloc[0].get("n_detections", -1) == len(cached_det):   # the detections file holds them all
            all_info.append(cached.iloc[0].to_dict())
            all_det.append(cached_det)
            print(f"    {s['stem']}: cached (--recompute to redo)")
            continue
        if s["jpeg"] is None:
            print(f"    {s['stem']}: no JPEG next to the raw file; skipped")
            continue
        planes, _ = bu.load_rggb_planes_dn(s["raw"])
        iso = int(meta.raw_metadata(s["raw"]).iso)
        c, lighting, _ = scene_calibration(args, calib, s["stem"], planes, iso)
        if denoiser_name.startswith("DnCNN"):
            c["denoiser"] = c_denoiser
        versions, times = detector_versions(planes, c)
        del planes
        phone = det.shrink(det.read_jpeg(s["jpeg"]))
        align = det.find_alignment(versions["my ISP"], phone)
        corr = align["corr"]
        versions = {v: det.to_reference_frame(img, align, phone.shape[:2]) for v, img in versions.items()}
        versions["phone JPEG"] = phone
        rows = []
        for v in DETECTOR_VERSIONS:
            d = det.detect(detector, versions[v], device, args.det_threshold)
            rows.append(d.assign(scene=s["stem"], version=v))
        for v in ("phone JPEG", "my ISP", "raw minimal"):
            ifig.save_display(versions[v], out_dir / "images" / f"{s['stem']}_{v.replace(' ', '_')}.jpg")
        total = sum(times.values())
        slow = max(times, key=times.get)
        info = {"scene": s["stem"], "iso": iso, "lighting": lighting, "hard": s["hard"], "objects": s["objects"],
                "rotation_quarter_turns": align["k"], "jpeg_scale": align["scale"], "jpeg_x0": align["x0"],
                "jpeg_y0": align["y0"], "orientation_correlation": corr, "alignment": det.ALIGN_METHOD,
                "denoiser": denoiser_name,
                "threshold": args.det_threshold, "pipeline_s": total, "slowest_stage": slow,
                "slowest_fraction": times[slow] / total, "n_detections": int(sum(len(r) for r in rows)),
                **{f"t_{n}": t for n, t in times.items()}}
        all_info.append(info)
        all_det.append(pd.concat(rows, ignore_index=True))
        pd.DataFrame(all_info).to_csv(info_csv, index=False)                    # saved after every scene
        pd.concat(all_det, ignore_index=True).to_csv(det_csv, index=False)
        n = {v: int((all_det[-1].version == v).sum()) for v in ("phone JPEG", "my ISP", "raw minimal")}
        print(f"    {s['stem']}: ISO {iso}, {lighting}, pipeline {total:.1f} s (slowest: {slow}); detections "
              f"phone {n['phone JPEG']}, mine {n['my ISP']}, raw {n['raw minimal']}"
              + ("" if align["scale"] < 1.05 else f"; JPEG zoomed x{align['scale']:.2f}")
              + ("" if corr > 0.5 else f"; WARNING JPEG match only {corr:.2f}"))
    info = pd.DataFrame(all_info)
    dets = pd.concat(all_det, ignore_index=True) if all_det else pd.DataFrame(columns=det.COLUMNS + ["scene", "version"])
    info.to_csv(info_csv, index=False)          # both files complete, cached scenes included: a run that computed
    dets.to_csv(det_csv, index=False)           # some scenes and reused others once left only the computed ones
    entries.update(detector_summary(args, info, dets, out_dir, data, denoiser_name))
    return entries


DETECTION_FIGURE_VERSIONS = ("phone JPEG", "my ISP", "raw minimal")
DETECTION_PAGE_SCENES = len(DETECTION_FIGURE_VERSIONS)     # scenes (rows) per detection figure page


def detection_pages(out_dir, dets, stems, per_page=DETECTION_PAGE_SCENES, versions=DETECTION_FIGURE_VERSIONS):
    """Every scene's images with every detection, for the three ISPs, `per_page` scenes per figure.

    Page 1 keeps the name partC_detections.png; later pages are partC_detections_2.png, _3.png, ...
    Pages left over from an earlier run with more scenes are deleted, so the folder never shows a
    stale page. Returns the list of paths written (empty if there are no scenes).
    """
    stems = list(stems)
    pages = [stems[i:i + per_page] for i in range(0, len(stems), per_page)]
    paths = [out_dir / ("partC_detections.png" if k == 0 else f"partC_detections_{k + 1}.png") for k in range(len(pages))]
    for old in out_dir.glob("partC_detections_*.png"):
        if old not in paths:
            old.unlink()
    for page, path in zip(pages, paths):
        ifig.detection_figure(out_dir / "images", dets, page, versions, path)
    return paths


def verdict(diff, se):
    """'helps' if with-minus-without is more than 2 se above 0, 'hurts' if more than 2 se below, else 'neutral'."""
    if np.isnan(diff) or np.isnan(se):
        return "n/a"
    return "helps" if diff > 2 * se else "hurts" if diff < -2 * se else "neutral"


def detector_summary(args, info, dets, out_dir, data, denoiser_name):
    """Tables, LaTeX, figure and results2.json entries from the per-scene detections and timings."""
    pd.DataFrame(info).to_csv(out_dir / "partC_scenes.csv", index=False)
    stems = list(info.scene)
    objects = dict(zip(info.scene, info.objects.fillna("")))
    per_scene = []
    for stem in stems:
        d = dets[dets.scene == stem]
        phone = d[d.version == "phone JPEG"]
        for v in DETECTOR_VERSIONS:
            dv = d[d.version == v]
            per_scene.append({"scene": stem, "version": v, "detections": len(dv),
                              "agreement": float("nan") if v == "phone JPEG" else det.agreement(dv, phone, args.det_iou),
                              "labels_found": det.labels_found(dv, objects[stem])})
    per_scene = pd.DataFrame(per_scene)
    per_scene.to_csv(out_dir / "partC_per_scene.csv", index=False)

    # ---- timing ----
    t_cols = [col for col in info.columns if col.startswith("t_")]
    share = (info[t_cols].div(info.pipeline_s, axis=0)).mean().sort_values(ascending=False)
    slowest = share.index[0][2:]
    frac = info[f"t_{slowest}"] / info.pipeline_s
    report.banner("DELIVERABLE", "C", f"end-to-end time of my pipeline, {len(info)} full frame(s) ({data})")
    report.table(["stage", "mean [s]", "share"],
                 [[col[2:], f"{info[col].mean():.2f}", f"{100 * share[col]:.0f}%"] for col in share.index]
                 + [["total", f"{info.pipeline_s.mean():.2f}", "100%"]], left=(0,))
    sd_total = info.pipeline_s.std(ddof=1) if len(info) > 1 else float("nan")
    spread = "" if np.isnan(sd_total) else f" ± {sd_total:.2f}"
    report.say(f"Per 12 MP frame, {denoiser_name}; total {info.pipeline_s.mean():.2f}{spread} s"
               f"{'' if np.isnan(sd_total) else ' (sd over frames)'}. Slowest stage: {slowest} ({100 * frac.mean():.0f}%). The phone "
               f"does this in a few milliseconds on dedicated ISP hardware.", indent=4, hang=4)

    # ---- detector, per version ----
    rows, latex_rows = [], []
    for v in DETECTOR_VERSIONS:
        ps = per_scene[per_scene.version == v]
        dv = dets[dets.version == v]
        conf, conf_se, conf_n = det.confidence_mean_se(dv)
        agr, agr_se = det.scene_mean_se(ps.agreement)
        lab, lab_se = det.scene_mean_se(ps.labels_found)
        rows.append({"version": v, "detections": len(dv), "confidence": conf, "confidence_se": conf_se,
                     "confidence_scenes": conf_n,
                     "agreement": agr, "agreement_se": agr_se, "labels_found": lab, "labels_found_se": lab_se})
    summ = pd.DataFrame(rows)
    summ.to_csv(out_dir / "partC_detector_summary.csv", index=False)
    pm = lambda x, s, d=3: "" if np.isnan(x) else report.pm(x, None if np.isnan(s) else s, d)
    report.banner("DELIVERABLE", "C", f"detector on {len(stems)} scene(s), {det.MODEL_NAME.split(' (')[0]} ({data})")
    report.table(["version", "detections", "mean confidence", "agrees w/ phone", "labels found"],
                 [[r.version, f"{r.detections}", pm(r.confidence, r.confidence_se), pm(r.agreement, r.agreement_se),
                   pm(r.labels_found, r.labels_found_se, 2)] for r in summ.itertuples()], left=(0,))
    report.say(f"Threshold {args.det_threshold}. Agreement with the phone JPEG: 2 x matches / (n_mine + n_phone), "
               f"a match being the same class with IoU > {args.det_iou}, mean ± se over scenes. Labels found: share "
               f"of the scene's hand-labeled COCO classes detected. Mean confidence: mean of per-scene means of the "
               f"detections above the threshold, se over scenes; a version that finds only easy objects scores "
               f"high, so it does not rank the versions.",
               indent=4, hang=4)

    # ---- which display stages help the detector ----
    base = per_scene[per_scene.version == "my ISP"].set_index("scene")
    effect = []
    for v, stage in STAGE_REMOVED.items():
        other = per_scene[per_scene.version == v].set_index("scene")
        rec = {"stage": stage}
        for m in ("agreement", "labels_found", "detections"):
            d = (base[m] - other[m]).astype(float)
            rec[m], rec[f"{m}_se"] = det.scene_mean_se(d)
        rec["verdict_phone"] = verdict(rec["agreement"], rec["agreement_se"])
        rec["verdict_labels"] = verdict(rec["labels_found"], rec["labels_found_se"])
        effect.append(rec)
    effect = pd.DataFrame(effect)
    effect.to_csv(out_dir / "partC_stage_effects.csv", index=False)
    report.table(["stage removed", "agreement: with - w/o", "verdict", "labels: with - w/o", "verdict"],
                 [[r.stage, pm(r.agreement, r.agreement_se), r.verdict_phone, pm(r.labels_found, r.labels_found_se, 2),
                   r.verdict_labels] for r in effect.itertuples()], left=(0, 2, 4))
    report.say("Paired over scenes: my ISP minus my ISP without that stage (the tone curve's removal keeps the "
               "exposure). helps / hurts: the difference is more than 2 se from 0; otherwise neutral (n/a below 2 "
               "scenes).", indent=4, hang=4)

    latex = out_dir / "partC_detector.txt"
    lf.generate_table([list(summ.version), [str(n) for n in summ.detections],
                       ["" if np.isnan(r.confidence) else lf.latex_pm(r.confidence, r.confidence_se, 3) for r in summ.itertuples()],
                       ["" if np.isnan(r.agreement) else lf.latex_pm(r.agreement, r.agreement_se, 3) for r in summ.itertuples()],
                       ["" if np.isnan(r.labels_found) else lf.latex_pm(r.labels_found, r.labels_found_se, 2)
                        for r in summ.itertuples()]],
                      ["Version", "Detections", "Mean confidence", "Agreement with phone", "Labeled classes found"],
                      caption=f"Pretrained detector ({det.MODEL_NAME}) on {len(stems)} scenes at confidence "
                              f"{args.det_threshold}. Agreement: 2 $\\\\times$ matches / (detections in both), a match "
                              f"being the same class with IoU $>$ {args.det_iou}; labeled classes found: share of the "
                              f"scene's hand-labeled COCO classes detected. Uncertainties are standard errors over "
                              f"scenes. Mean confidence: mean of per-scene means of the detections above the threshold, "
                              f"a conditional mean that rises when only easy objects are found. No version is ground truth.",
                      output_path=str(latex), VERBOSE=False, align="lrrrr", label="tab:partC_detector")
    print(f"    LaTeX: {report.rel(latex)}")
    print("    tables (CSV): partC_detector_summary.csv, partC_stage_effects.csv, partC_per_scene.csv, "
          "partC_detections.csv")
    figs = detection_pages(out_dir, dets, stems)
    print(f"    figures: {report.rel(figs[0])}" + (f" ... {figs[-1].name} ({len(figs)} pages, every scene)"
                                                      if len(figs) > 1 else ""))

    s = summ.set_index("version")
    pair = lambda v, m: res.pair(round(float(s.loc[v, m]), 4), round(float(s.loc[v, f"{m}_se"]), 4)) \
        if not np.isnan(s.loc[v, m]) and not np.isnan(s.loc[v, f"{m}_se"]) else None
    return {"latency_full_pipeline_ms": res.pair(round(1e3 * info.pipeline_s.mean(), 1), round(1e3 * sd_total, 1))
            if not np.isnan(sd_total) else None,
            "slowest_stage_name": slowest,
            "slowest_stage_fraction": res.pair(round(float(frac.mean()), 4), round(float(frac.std(ddof=1)), 4))
            if len(frac) > 1 else None,
            "detector_model": det.MODEL_NAME, "detector_confidence_threshold": args.det_threshold,
            "n_detector_scenes": len(stems),
            "detections_phone_isp": int(s.loc["phone JPEG", "detections"]),
            "detections_my_isp": int(s.loc["my ISP", "detections"]),
            "detections_raw_minimal": int(s.loc["raw minimal", "detections"]),
            "detector_mean_confidence_phone_isp": pair("phone JPEG", "confidence"),
            "detector_mean_confidence_my_isp": pair("my ISP", "confidence"),
            "detector_mean_confidence_raw_minimal": pair("raw minimal", "confidence"),
            "detector_agreement_my_isp_vs_phone": pair("my ISP", "agreement"),
            "detector_agreement_raw_minimal_vs_phone": pair("raw minimal", "agreement"),
            "detector_agreement_definition": f"2 x matches / (detections in both images), per scene, mean ± se over "
                                             f"scenes; a match is the same COCO class with IoU > {args.det_iou}, "
                                             f"matched greedily by score; scenes where neither image has a detection "
                                             f"are left out"}


def _not_yet(name):
    def run(args):
        announce(args, name.split(",")[0])
        print(f"  {name}: not implemented yet (see PROJECT2_TRACKER.md)")
        return {}
    return run


# =============================================================================
# --demo: one raw file through the pipeline, narrated, then the project's key figures
# =============================================================================

FIGURES_DIR = Path("Figures")   # the README's committed figures; output/ is searched when one is missing
DEMO_FIGURES = (
    ("part0_crop_busiest.png", "Part 0: demosaicing scored against a reference built from an averaged burst"),
    ("partA_shading_maps.png", "Part A: lens-shading maps per Bayer channel, measured from flat fields"),
    ("partA_ablation_crops.png", "Part A: ablation, the same crop with each stage removed or moved"),
    ("noise_iso_K_vs_iso.png", "Noise: conversion gain vs. ISO; the analog gain stops near ISO 430"),
    ("partB_crop_dncnn_wins.png", "Part B: learned denoiser vs. non-local means, a crop where the DnCNN wins"),
    ("partB_crop_dncnn_loses.png", "Part B: and a crop where the DnCNN loses"),
    ("partC_detections_6.png", "Part C: detections on the phone JPEG, my ISP and the minimal raw path"),
)
# Center of the apple in the ISO 2000 still life, image pixels (x from the left, y from the top),
# measured by hand on the full 4032 x 3024 frame: the denoiser close-up's default crop.
DEMO_APPLE_XY = (3425, 325)
DEMO_WIDTH = 95          # characters per line of the demo's terminal text (readable in a recording)
# Short, wide figures: shown at the full screen width instead of the --demo-window size.
DEMO_WIDE_FIGURES = {"partA_shading_maps.png", "partB_crop_dncnn_wins.png", "partB_crop_dncnn_loses.png"}


def demo_caption(stage, c, lighting, model, exposure=None):
    """One plain-language line per stage, with the numbers this run uses."""
    k = isp.wb_gains4(c["wb_gains"]).ravel()
    sigma, amount = c["sharpen"]
    n_def = 0 if c.get("defects") is None else len(c["defects"])
    shade = (f"corners brightened up to x{1 / float(np.min(c['shading'])):.1f}" if c.get("shading") is not None
             else "no shading map calibrated: skipped")
    return {
        "black": f"Black level: subtract {', '.join(f'{v:.1f}' for v in c['black'])} DN (R, G1, G2, B), divide by "
                 f"the range to saturation: 0 = black, 1 = full scale",
        "defects": f"Defect correction: {n_def} hot or stuck pixels replaced by the median of same-color neighbors",
        "shading": f"Lens shading: divide by the flat-field map ({shade})",
        "wb": f"White balance ({lighting}): gains R {k[0]:.2f}, G 1.00, B {k[3]:.2f}, from the gray patches",
        "denoise": f"Denoising: non-local means after a variance-stabilizing transform "
                   f"(noise model var = {model['a']:.2e} x + {max(model['b'], 0):.1e})",
        "demosaic": "Demosaicing (Malvar-He-Cutler): four half-resolution planes -> full-resolution RGB",
        "color": "Color matrix: camera RGB -> linear sRGB, from the color-checker calibration",
        "tone": "Exposure and sRGB tone curve: linear light -> display"
                + (f" (exposure x{exposure:.2f})" if exposure is not None else ""),
        "sharpen": f"Sharpening: unsharp mask, sigma {sigma:g} px, amount {amount:g}",
    }[stage]


def demo_say(text, indent=0, hang=0):
    """report.say at the demo's line width (DEMO_WIDTH)."""
    report.say(text, indent, hang, width=DEMO_WIDTH)


def run_demo(args):
    """--demo: one raw file through the correct pipeline, one stage at a time, each stage's result
    shown in a window at --demo-window for --demo-seconds; then the finished image; then the
    project's key figures (DEMO_FIGURES, from Figures/ or the output folder). After the finished
    image, one full-screen sheet puts every stage's preview side by side; DEMO_WIDE_FIGURES are shown
    at the full screen width, everything else at --demo-window. For a screen
    recording without narration: the terminal says what each step does, the window shows it.
    Writes the previews to <output>/demo/; touches nothing else (no results2.json)."""
    raw = Path(args.demo_raw or args.sample_scene)
    if not raw.exists():
        raise SystemExit(f"--demo: no raw file at {report.rel(raw)} (--demo-raw PATH)")
    viewer = demo.Viewer(args.demo_viewer, demo.parse_window(args.demo_window), args.demo_seconds)
    out_dir = args.output / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in [*out_dir.glob("*.jpg"), *out_dir.glob("apple_*.png")]:
        old.unlink()
    step = lambda text: (print(), demo_say(text, indent=2, hang=4), sys.stdout.flush(),
                         time.sleep(min(1.0, args.demo_seconds / 4)))

    print()
    demo_say("Note: I am not yet ready to share my voice with AI and therefore I will not be talking during "
               "this video. Instead, the terminal will print what is happening at each stage and a window will "
               "show the results as the image goes through my ISP.  Enjoy!")
    print()
    # pause for 3 seconds to let the user read the note before starting the demo
    time.sleep(3)

    report.banner("DEMO", "ISP", f"{raw.name}: raw sensor data -> finished image")
    demo_say(viewer.describe(), indent=4, hang=4)
    demo_say(f"saving previews and crops to {report.rel(out_dir)}/ (--output sets the folder)", indent=4, hang=4)
    planes, _ = bu.load_rggb_planes_dn(raw)
    md = meta.raw_metadata(raw)
    iso = int(md.iso)
    calib = cal.load_calibration()
    c, lighting, model = scene_calibration(args, calib, raw.stem, planes, iso)
    step(f"Raw file: {planes.shape[2] * 2} x {planes.shape[1] * 2} px, ISO {iso}, {md.exposure_s:.4g} s; "
         f"four Bayer planes of 12-bit numbers. Nothing done yet: a gray veil (the black level) and a green cast")
    first = demo.save_rgb(demo.stage_preview(planes, args.saturation, "raw"), out_dir / "00_raw.jpg")
    viewer.show(first, "Raw sensor data (Bayer planes, gamma for viewing)")

    shown = {"n": 0}
    stages = [s for s in isp.BASELINE]

    def before(stage):
        shown["n"] += 1
        line = f"{shown['n']}/{len(stages)}  {demo_caption(stage, c, lighting, model)} ..."
        print("\n" + textwrap.fill(line, width=DEMO_WIDTH - 8, initial_indent="  ", subsequent_indent="        "),
              end="", flush=True)                       # the stage's time follows on the same line

    def after(stage, x, seconds, exposure):
        print(f" {seconds:.1f} s", flush=True)
        kind = "display" if stage in ("tone", "sharpen") else "linear"
        title = f"{shown['n']}/{len(stages)}  after {stage}" + ("" if kind == "display" else " (gamma for viewing)")
        f = demo.save_rgb(demo.stage_preview(x, args.saturation, kind), out_dir / f"{shown['n']:02d}_{stage}.jpg")
        viewer.show(f, title)

    t0 = time.perf_counter()
    out, info = isp.run_pipeline(planes, c, before_stage=before, after_stage=after)
    total = sum(info["times"].values())
    final = demo.save_rgb(out, out_dir / f"{raw.stem}_final.jpg")
    step(f"Done: {total:.1f} s of processing for {out.shape[1]} x {out.shape[0]} px "
         f"({time.perf_counter() - t0 - total:.0f} s more spent showing the steps). Finished image:")
    viewer.show(final, f"My ISP: {raw.name}, finished")

    step("Every stage side by side:")
    tiles = [(out_dir / "00_raw.jpg", "0 raw")] + [(out_dir / f"{k:02d}_{s}.jpg", f"{k} {s}")
                                                    for k, s in enumerate(stages, 1)]
    sheet = demo.contact_sheet(tiles, out_dir / f"{len(stages) + 1:02d}_all_stages.jpg",
                               note="0-7: sensor / linear data,\nshown with a plain gamma\nfor viewing.\n8-9: the display image.")
    viewer.show(sheet, f"{raw.name}: every stage of my ISP, side by side", viewer.full_window())

    demo_denoisers(args, viewer, out_dir, step, calib)

    figures = [(demo_figure_path(name, args.output), caption) for name, caption in DEMO_FIGURES]
    if any(f for f, _ in figures):
        step("Results from the rest of the project:")
    for f, caption in figures:
        if f is None:
            continue
        demo_say(caption, indent=4, hang=4)
        viewer.show(f, caption, viewer.wide_window(f) if f.name in DEMO_WIDE_FIGURES else None)
    missing = [name for (name, _), (f, _) in zip(DEMO_FIGURES, figures) if f is None]
    if missing:
        print()
        demo_say(f"not found (run the parts first): {', '.join(missing)}", indent=4, hang=4)
    print()
    demo_say(f"previews, the finished image and the denoiser crops: {report.rel(out_dir)}/", indent=2, hang=4)
    demo_say(f"Thank you!")
    return 0


def demo_denoisers(args, viewer, out_dir, step, calib):
    """The denoisers on fine detail: one noisy still-life frame, a crop of the red apple's skin.

    Full data: the ISO 2000 still life (--demosaic-burst). The crop (--demo-crop plane px, twice
    that in image px) is centered on --demo-apple (x, y in image pixels; default DEMO_APPLE_XY, the
    apple measured by hand) or, with --demo-apple auto, on the
    reddest region of frame 0 (demo.reddest_region), and a thumbnail shows where it is. Sample
    data: the committed crop, which holds grass and no apple; same comparison.

    Exactly Part B's construction (lrn.burst_pairs): the burst aligned with --align, the noise
    model from frame 0 with the dark-frame floor, frame 1 as loaded as the noisy input, the mean of
    the other frames moved onto it as the clean reference. NLM, the supervised DnCNN and the
    Noise2Noise DnCNN (each if its model file exists) denoise it in the stabilized domain, and
    everything is rendered like Part B (Part A's stages, no denoising, no sharpening, the clean
    image's exposure). Scores: display PSNR against the clean crop and the detail energy ratio
    (learned.detail_verdict). Saved: apple_clean, apple_noisy, apple_<method> (PNG, display, one
    pixel per pixel) and apple_denoisers.png (all of them plus difference images).
    """
    size = args.demo_crop
    span = args.saturation - args.black_level
    burst_dir = Path(args.demosaic_burst)
    paths = sorted(meta.get_image_paths(burst_dir)) if burst_dir.exists() else []
    if len(paths) < lrn.TEST_FRAMES + 2:          # the full still life is not on this machine
        source = part0_source(args)
        where = (f"the committed crop (grass; the apple is only in the full burst, {report.rel(burst_dir)}, "
                 f"which is not here" + (", so --demo-apple is ignored)" if args.demo_apple is not None else ")"))
        full_shape = source["full_plane_shape"] or FULL_PLANE_SHAPE
    else:
        frame0, pattern = bu.load_rggb_planes(paths[0], args.black_level, args.saturation)
        gains, _, _ = cal.white_balance_gains(STILL_LIFE_LIGHTING)
        if args.demo_apple is None:
            args.demo_apple = DEMO_APPLE_XY
        if args.demo_apple == "auto":
            center, score = demo.reddest_region(frame0, gains)
            how = (f"the reddest region of frame 0 (R / max(G, B) = {score:.1f}), image x = "
                   f"{2 * center[1]}, y = {2 * center[0]}")
        else:
            x, y = args.demo_apple
            center = demo.image_to_plane(x, y, pattern)
            how = f"image x = {x}, y = {y} (--demo-apple X,Y to move it)"
        origin = demo.crop_origin(center, size, frame0.shape[1:])
        loc = demo.locator(frame0, gains, origin, size, out_dir / "apple_where.jpg")
        del frame0
        with contextlib.redirect_stdout(io.StringIO()) as said:    # the lens check prints a 104-char line
            source = burst_source(burst_dir, args, crop=size, at=origin)
        for line in said.getvalue().splitlines():
            demo_say(line, indent=4, hang=4)
        where = f"{burst_dir.name}, centered on {how}"
        full_shape = FULL_PLANE_SHAPE
    iso = source["isos"][0]
    stack, shifts, raw = bu.aligned_frames(source["frames"](), align_interp(args), keep_raw=True)
    e = bu.valid_margin(shifts) + ALIGN_EDGE
    stack, raw = stack[:, :, e:-e, e:-e], raw[:, :, e:-e, e:-e]
    px = f"{2 * stack.shape[3]} x {2 * stack.shape[2]} px"
    step(f"Denoisers on fine detail: one frame of the ISO {iso} still life, a {px} crop of {where}. The clean "
         f"reference is the mean of the other {len(stack) - 1} frames of the burst, aligned.")
    if source.get("cache") is None and source["origin"] is not None and (out_dir / "apple_where.jpg").exists() \
            and source["name"] == burst_dir.name:
        viewer.show(out_dir / "apple_where.jpg", f"Where the crop is ({source['name']}, frame 0)")
    floor = cal.read_noise_floor(calib, iso, span)
    bp = lrn.burst_pairs(stack, raw=raw, shifts=shifts, floor=floor, interpolation=align_interp(args))
    pair, model = bp["pairs"][0], bp["model"]
    a, b = model["a"], max(model["b"], 0.0)
    methods = [("NLM", isp.nlm_denoise_planes)]
    for name, path in (("DnCNN", Path(args.model)), ("N2N", Path(args.n2n_model))):
        if path.exists():
            net, _ = lrn.load_model(path)
            methods.append((name, functools.partial(lrn.learned_denoise_planes, net=net, device="cpu")))
        else:
            demo_say(f"({name} skipped: no model at {report.rel(path)})", indent=4)
    origin = source["origin"] if source["origin"] is not None else (0, 0)
    origin = (origin[0] + e, origin[1] + e)
    sl_cal = still_life_calibration(args, calib, iso, origin, stack.shape[2:], full_shape)
    render = ("defects", "shading", "wb", "demosaic", "color", "tone")
    sl_cal["exposure"] = None
    clean, tinfo = isp.run_pipeline(pair["truth"], sl_cal, render)
    sl_cal["exposure"] = tinfo["exposure"]
    planes = {"noisy": pair["noisy"]}
    for name, fn in methods:
        planes[name] = fn(pair["noisy"], a, b)
    m = PARTB_MARGIN
    versions, scores = {}, {}
    demo.save_rgb(clean, out_dir / "apple_clean.png")
    viewer.show(out_dir / "apple_clean.png", "Clean reference: the aligned mean of the other frames")
    for name, pl in planes.items():
        img, _ = isp.run_pipeline(pl, sl_cal, render)
        versions[name] = img
        v = lrn.detail_verdict(img[m:-m, m:-m], clean[m:-m, m:-m])
        scores[name] = {"psnr": dm.psnr(img, clean, 1.0, m), "energy_ratio": v["energy_ratio"], "kept": v["kept"]}
        f = demo.save_rgb(img, out_dir / f"apple_{name.lower()}.png")
        s = scores[name]
        demo_say(f"{name:5s}  {s['psnr']:.2f} dB against the clean crop; fine detail x{s['energy_ratio']:.2f} of the "
                   f"clean crop's, correlation {s['kept']:.2f}", indent=4, hang=7)
        viewer.show(f, f"{'One noisy frame' if name == 'noisy' else name}: {s['psnr']:.2f} dB, "
                       f"detail x{s['energy_ratio']:.2f}")
    fig = demo.denoiser_figure(clean, versions, scores, out_dir / "apple_denoisers.png",
                               f"Denoisers on fine detail: ISO {iso}, {px} crop "
                               f"(PSNR against the aligned burst mean; detail = high-pass energy vs. the clean crop)")
    step("Side by side, with each one's difference from the clean crop (noise left in, detail removed, "
         "anything invented):")
    viewer.show(fig, "Denoisers side by side", viewer.wide_window(fig))


def demo_figure_path(name, output):
    """A key figure from Figures/, else the newest copy under the output folder, else None."""
    if (FIGURES_DIR / name).exists():
        return FIGURES_DIR / name
    hits = sorted(Path(output).rglob(name), key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


PARTS = {"calibration": run_calibration,
         "noise_iso": run_noise_iso,
         "part0": run_part0,
         "part_a": run_part_a,
         "part_b": run_part_b,
         "part_c": run_part_c}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_argument_group("parts (none given = all)")
    steps.add_argument("--calibrate", dest="calibration", action="store_true",
                       help="dark frames, flat fields, PTC -> calibration/ (--data full only)")
    steps.add_argument("--noise-iso", dest="noise_iso", action="store_true",
                       help="K vs. ISO over the still-life bursts, and whether the raw noise is white (review R1)")
    steps.add_argument("--part0", action="store_true", help="demosaicing vs. the averaged-burst reference")
    steps.add_argument("--part-a", dest="part_a", action="store_true", help="classical pipeline and ablation")
    steps.add_argument("--part-b", dest="part_b", action="store_true", help="learned denoiser")
    steps.add_argument("--part-c", dest="part_c", action="store_true", help="ONNX latency and detector")
    dm_ = p.add_argument_group("--demo: one raw file through the pipeline, narrated, for a screen recording")
    dm_.add_argument("--demo", action="store_true",
                     help="run the pipeline stage by stage on --demo-raw, showing each result, then the key figures; "
                          "runs nothing else")
    dm_.add_argument("--demo-raw", type=Path, default=None, help="raw file (default: --sample-scene)")
    dm_.add_argument("--demo-seconds", type=float, default=5.0, help="seconds each image stays up (default 5)")
    dm_.add_argument("--demo-window", default="700,60,760,620",
                     help="where the image window goes: x,y,width,height in screen points from the top-left "
                          "(default 700,60,760,620; put the terminal at the left)")
    dm_.add_argument("--demo-apple", type=demo.parse_point, default=None, metavar="X,Y",
                     help=f"center of the denoiser close-up in image pixels of the full frame, x (from the "
                          f"left) then y (from the top), as an image viewer shows them, e.g. --demo-apple "
                          f"{DEMO_APPLE_XY[0]},{DEMO_APPLE_XY[1]} (the default: the apple in the ISO 2000 still "
                          f"life); 'auto' finds the reddest region instead. Needs the full burst on disk "
                          f"(--demosaic-burst); used with or without --data full")
    dm_.add_argument("--demo-crop", type=int, default=192,
                     help="side of the denoiser close-up in plane pixels (default 192 = 384 x 384 image px)")
    dm_.add_argument("--demo-viewer", choices=("auto", "tk", "preview", "none"), default="auto",
                     help="tk (matplotlib window), preview (macOS Preview via AppleScript), none (print paths); "
                          "auto: tk if available, else preview on macOS")

    p.add_argument("--data", choices=("sample", "full"), default="sample",
                   help="'sample' (default): the committed sample_data/; 'full': the capture set in images/")
    p.add_argument("--output", type=Path, default=None,
                   help=f"output folder (default: {DEFAULT_OUTPUT}, or {DEFAULT_OUTPUT}/sample for --data sample)")
    p.add_argument("--results", type=Path, default=None,
                   help="results file (default: results2.json for --data full, <output>/results2.json for sample)")
    p.add_argument("--no-results", action="store_true", help="compute and print; do not write the results file")
    p.add_argument("--expected-lens", default=EXPECTED_LENS, help="LensModel every input must have ('any' disables)")
    p.add_argument("--black-level", type=float, default=BLACK_LEVEL_DN, help="black level in DN (Project 1)")
    p.add_argument("--saturation", type=float, default=SATURATION_DN, help="saturation in DN (Project 1)")

    p0 = p.add_argument_group("Part 0 options")
    p0.add_argument("--demosaic-burst", type=Path, default=DEMOSAIC_BURST_DIR,
                    help=f"--data full: burst folder for the reference (default: {DEMOSAIC_BURST_DIR})")
    p0.add_argument("--sample-burst", type=Path, default=SAMPLE_BURST,
                    help=f"--data sample: the committed burst crop (default: {SAMPLE_BURST})")
    p0.add_argument("--max-frames", type=int, default=None, help="use only the first N frames")
    p0.add_argument("--tiles", type=int, nargs=2, default=list(mt.DEFAULT_TILES), metavar=("ROWS", "COLS"),
                    help=f"tiles for the uncertainty (default: {mt.DEFAULT_TILES[0]} {mt.DEFAULT_TILES[1]})")
    p0.add_argument("--recompute", action="store_true", help="ignore the cached burst average")
    p0.add_argument("--align", choices=("fourier", "bilinear"), default="fourier",
                    help="resampling for burst alignment and for moving truths (Parts 0, A, B, noise-iso): fourier "
                         "(all-pass, default) or bilinear (blurs the truth, favoring smooth outputs; review R17)")

    pa = p.add_argument_group("calibration and Part A options")
    pa.add_argument("--dark-frames", type=Path, default=DARK_FRAMES_DIR,
                    help=f"folder of per-ISO dark-frame folders (default: {DARK_FRAMES_DIR})")
    pa.add_argument("--linearity", type=Path, default=LINEARITY_DIR,
                    help=f"white flat-field pairs, current Lightroom profile (default: {LINEARITY_DIR})")
    pa.add_argument("--sample-scene", type=Path, default=SAMPLE_SCENE,
                    help=f"raw frame for the full-resolution run (default: {SAMPLE_SCENE})")
    pa.add_argument("--still-life-bursts", type=Path, default=STILL_LIFE_BURSTS,
                    help=f"--noise-iso, --data full: folder of the per-ISO burst folders (default: {STILL_LIFE_BURSTS})")

    pb = p.add_argument_group("Part B options")
    pb.add_argument("--model", type=Path, default=MODEL_PATH,
                    help=f"trained model to load (and, with --data full, to save) (default: {MODEL_PATH})")
    pb.add_argument("--retrain", action="store_true", help="train even if --model exists")
    pb.add_argument("--shift-truth", dest="shift_truth", action=argparse.BooleanOptionalAction, default=True,
                    help="score and fit each burst frame as loaded, moving the leave-one-out truth onto it (default); "
                         "--no-shift-truth resamples the frame onto frame 0's grid instead (review R1)")
    pb.add_argument("--train-steps", type=int, default=None,
                    help=f"training steps (default: {lrn.STEPS} full, {SAMPLE_TRAIN_STEPS} sample)")
    pb.add_argument("--train-isos", type=int, nargs="+", default=list(lrn.TRAIN_ISOS),
                    help=f"burst ISOs whose noise models are used in training (default: {' '.join(map(str, lrn.TRAIN_ISOS))})")
    pb.add_argument("--n2n", action="store_true",
                    help=f"train and score the Noise2Noise model too (ambition item; scored anyway once {N2N_MODEL_PATH} exists)")
    pb.add_argument("--n2n-model", type=Path, default=N2N_MODEL_PATH,
                    help=f"Noise2Noise model to load (and, with --data full, to save) (default: {N2N_MODEL_PATH})")
    pb.add_argument("--detector-scenes", type=Path, default=DETECTOR_SCENES_DIR,
                    help=f"folder of the detector scenes: Part B's clean training scenes, Part C's test (default: "
                         f"{DETECTOR_SCENES_DIR})")

    pc = p.add_argument_group("Part C options")
    pc.add_argument("--latency-runs", type=int, default=10, help="timed runs of the learned stage (first one extra, discarded)")
    pc.add_argument("--partc-denoiser", choices=("dncnn", "nlm"), default="dncnn",
                    help="denoiser in my pipeline for Part C (default: the Part B DnCNN; NLM if no model)")
    pc.add_argument("--det-threshold", type=float, default=det.THRESHOLD, help=f"detector confidence (default: {det.THRESHOLD})")
    pc.add_argument("--det-iou", type=float, default=det.MATCH_IOU, help=f"IoU for a match (default: {det.MATCH_IOU})")
    return p


def resolve_paths(args):
    """Fill --output and --results from --data: sample runs never touch the repo's results2.json."""
    if args.output is None:
        args.output = DEFAULT_OUTPUT if args.data == "full" else DEFAULT_OUTPUT / "sample"
    if args.results is None:
        args.results = res.RESULTS if args.data == "full" else args.output / "results2.json"
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"data: {data_label(args)}\noutput: {report.rel(args.output)}; results: {report.rel(args.results)}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    resolve_paths(args)
    if args.demo:
        return run_demo(args)
    chosen = [name for name in PARTS if getattr(args, name)] or list(PARTS)
    entries = {}
    for name in chosen:
        print(f"\n=================== {name} ({args.data} data) ===================")
        entries.update(PARTS[name](args))

    if args.no_results:
        print(f"\n--no-results: {report.rel(args.results)} not written")
        results, _ = res.load(args.results)
        results.update(entries)
    else:
        results = res.update(entries, path=args.results)
        print(f"\nWrote {len(entries)} entries to {report.rel(args.results)}")
    res.print_todo(results, label=report.rel(args.results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
