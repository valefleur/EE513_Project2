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
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import my_library.burst as bu
import my_library.calibration as cal
import my_library.crop_figures as cf
import my_library.demosaic as dm
import my_library.image_metadata as meta
import my_library.isp as isp
import my_library.isp_figures as ifig
import my_library.latex_formatter as lf
import my_library.metrics as mt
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


def burst_source(burst_dir, args, crop=None):
    """A burst folder of raw files as the source dict part0_source describes.

    crop=None: full frames, cached as .npz under output/part0 (Part 0 and Part A). crop=size:
    the central size x size plane pixels of every frame, not cached (the noise sweep, which
    needs noise statistics, not the whole scene). Every file is checked with check_lens.
    """
    paths = sorted(meta.get_image_paths(burst_dir))[:args.max_frames]
    if len(paths) < 2:
        raise SystemExit(f"{report.rel(burst_dir)}: need at least two raw frames, found {len(paths)}")
    load = lambda p: bu.load_rggb_planes(p, args.black_level, args.saturation)[0]
    if crop is None:
        frames, cache, origin = (lambda: (load(p) for p in paths)), args.output / "part0" / f"burst_average_{burst_dir.name}.npz", (0, 0)
    else:
        def cut(planes):
            r0, c0 = max((planes.shape[1] - crop) // 2, 0), max((planes.shape[2] - crop) // 2, 0)
            return planes[:, r0:r0 + crop, c0:c0 + crop]
        frames, cache, origin = (lambda: (cut(load(p)) for p in paths)), None, None
    return {"name": burst_dir.name, "where": report.rel(burst_dir), "lens": check_lens(paths, args.expected_lens),
            "isos": sorted({int(meta.raw_metadata(p).iso) for p in paths}),
            "files": [Path(p).name for p in paths], "paths": paths, "frames": frames, "cache": cache,
            "origin": origin, "full_plane_shape": None}


def full_plane_shape(mosaic_shape, pattern):
    """Plane shape of a full frame after the RGGB crop (dm.align_to_rggb): ((H - dr) // 2, (W - dc) // 2)."""
    dr, dc = dm.rggb_offset(pattern)
    return ((mosaic_shape[0] - dr) // 2, (mosaic_shape[1] - dc) // 2)


def burst_average(source, black_level, saturation, recompute=False):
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
    if cache is not None and cache.exists() and not recompute:
        z = np.load(cache, allow_pickle=False)
        if list(z["files"]) == files and float(z["black"]) == black_level and float(z["sat"]) == saturation:
            print(f"  burst average loaded from cache {report.rel(cache)} (--recompute to rebuild)")
            out = {k: z[k] for k in ("mean", "mean_even", "mean_odd", "first", "shifts", "responses")}
            out.update(n=int(z["n"]), n_even=int(z["n_even"]), n_odd=int(z["n_odd"]), files=files)
            return out
    print(f"  aligning and averaging {len(files)} frames (one pass, one frame in memory) ...")
    out = bu.average_burst_planes(source["frames"]())
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, files=np.array(files), black=black_level, sat=saturation,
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
    avg = burst_average(source, args.black_level, args.saturation, args.recompute)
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
        rows = [[f"{r.iso}", r.channel, f"{r.black_dn:.3f} ± {r.black_se_dn:.3f}", f"{r.read_dn:.2f}", f"{r.fpn_dn:.2f}"]
                for r in dark.itertuples()]
        report.table(["ISO", "channel", "black [DN]", "read noise [DN]", "dark FPN [DN]"], rows, left=(1,))
        latex = out_dir / "partA_dark_frames.txt"
        lf.generate_table([[str(r.iso) for r in dark.itertuples()], list(dark.channel),
                           [lf.latex_pm(r.black_dn, r.black_se_dn, 3) for r in dark.itertuples()],
                           [f"{v:.2f}" for v in dark.read_dn], [f"{v:.2f}" for v in dark.fpn_dn]],
                          ["ISO", "Channel", "Black level (DN)", "Read noise (DN)", "Dark FPN (DN)"],
                          caption="Dark frames (lens capped, 1/10 s, current Lightroom profile): black level as the "
                                  "mean of per-pixel means, its standard error from the spread of the frame means "
                                  "(sd / sqrt(N)), read noise as the rms temporal "
                                  "sd of one frame, fixed-pattern noise as the spread of per-pixel means with the "
                                  "temporal part removed. Defective pixels excluded.",
                          output_path=str(latex), VERBOSE=False, align="llrrr", label="tab:partA_dark")
        print(f"    LaTeX: {report.rel(latex)}")
    print(f"  wrote {report.rel(cal.CAL_DIR)}/: dark_frames.csv, defect_pixels.csv ({len(defects)} rows)"
          f"{', noise_model.csv' if noise_rows else ''}{', shading_rggb.npy/.json' if flats else ''}")
    return {}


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


def burst_noise_row(source, args):
    """One burst -> one row of the sweep: leave-one-out K per pixel and from block means, the
    neighbor correlations of the scene-free difference, and the DNG's own noise model.

    K_expected = P1's ISO 64 K x ISO / 64 is what K would be if ISO were pure analog gain.
    """
    avg = bu.average_burst_planes(source["frames"]())
    n, iso, edge = avg["n"], source["isos"][0], bu.valid_margin(avg["shifts"])
    crop = (slice(None), slice(edge, -edge), slice(edge, -edge))
    first = avg["first"][crop].astype(np.float64)
    loo = bu.leave_one_out_mean(avg["mean"][crop], first, n)
    span = args.saturation - args.black_level
    w = nx.noise_whiteness(first, loo, n, span)
    b = w["blocks"].set_index("k")
    vendor = nx.vendor_noise(source["paths"][0], span) if source.get("paths") else \
        {"K_vendor": None, "read_vendor_e": None, "baseline_ev": None}    # the sample has no DNG of the burst
    row = {"burst": source["name"], "iso": iso, "frames": n, "region_px": f"{first.shape[2] * 2} x {first.shape[1] * 2}",
           "K_expected": P1_K_ISO64 * iso / 64, "K_vendor": vendor["K_vendor"], "read_vendor_e": vendor["read_vendor_e"],
           "baseline_ev": vendor["baseline_ev"], "k_ref": w["k_ref"], "K_ratio_ref_to_1": w["k_ratio"],
           "frame0_gain_max_dev": float(np.max(np.abs(w["gains"] - 1)))}
    for k in b.index:
        row.update({f"K_{k}": b.loc[k, "K"], f"K_{k}_sd": b.loc[k, "K_sd"], f"read_e_{k}": b.loc[k, "read_e"]})
    row.update({"K_ref": b.loc[w["k_ref"], "K"], "K_ref_sd": b.loc[w["k_ref"], "K_sd"]})
    for (dr, dc), (rho, se, _) in w["rho"].items():
        row.update({f"rho_{dr}{dc}": rho, f"rho_{dr}{dc}_se": se})
    return row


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
    rows = []
    for source in noise_sources(args):
        print(f"  {source['where']}: ISO {source['isos'][0]}, {len(source['files'])} frames ...")
        rows.append(burst_noise_row(source, args))
    t = pd.DataFrame(rows)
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
    report.say(f"Test 2, K vs. ISO. Expected = P1's ISO 64 K ({P1_K_ISO64} DN/e-) x ISO / 64; vendor = the DNG's "
               "NoiseProfile S x span; BaselineExposure = EV added by the raw converter, not in the DN.", indent=4, hang=4)
    fmt = lambda v, d=3: "--" if v is None or pd.isna(v) else f"{v:.{d}f}"
    report.table(["ISO", "K_1", "K_ref", "expected", "K_ref / exp.", "vendor", "read_1 [e-]", "BaselineExp."],
                 [[f"{r.iso}", fmt(r.K_1), fmt(r.K_ref), fmt(r.K_expected),
                   fmt(r.K_ref / r.K_expected, 2), fmt(r.K_vendor), fmt(r.read_e_1, 2),
                   fmt(r.baseline_ev, 2)] for r in t.itertuples()])

    latex = out_dir / "noise_iso.txt"
    lf.generate_table([[str(v) for v in t.iso], [lf.latex_pm(r.K_1, r.K_1_sd, 3) for r in t.itertuples()],
                       [str(v) for v in t.k_ref], [lf.latex_pm(r.K_ref, r.K_ref_sd, 3) for r in t.itertuples()]]
                      + [[fmt(v) for v in t.K_expected], [fmt(v) for v in t.K_vendor],
                         [lf.latex_pm(r.rho_01, r.rho_01_se, 3) for r in t.itertuples()],
                         [lf.latex_pm(r.rho_02, r.rho_02_se, 3) for r in t.itertuples()], [fmt(v, 2) for v in t.baseline_ev]],
                      ["ISO", "$K_1$ (DN/e$^-$)", "$k$", "$K_k$ (DN/e$^-$)", "ISO-scaled P1", "DNG NoiseProfile",
                       r"$\rho_{0,1}$", r"$\rho_{0,2}$", "BaselineExposure (EV)"],
                      caption=f"Conversion gain per still-life burst ({data}). $K_1$: leave-one-out fit per pixel "
                              f"(frame 0, brightness-matched, vs. the mean of the other frames); $K_k$: the same fit on "
                              f"$k \\times k$ block means, equal to $K_1$ for white noise. ISO-scaled "
                              f"P1: {P1_K_ISO64} DN/e$^-$ at ISO 64 $\\times$ ISO/64. $\\rho$: correlation of the "
                              f"scene-free difference between mosaic neighbors one and two pixels apart. "
                              f"Uncertainties: fit standard errors; $1/\\sqrt{{\\text{{pairs}}}}$ for $\\rho$.",
                      output_path=str(latex), VERBOSE=False, align="rrrrrrrrr", label="tab:noise_iso")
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
    Noise model for denoising: fitted from frame 0 against the leave-one-out mean
    (bu.noise_model_from_burst), no spatial assumption needed.
    Then the same pipeline at full resolution on the committed detector frame, timed per stage.
    """
    data = announce(args, "Part A")
    out_dir = args.output / "partA"
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = cal.load_calibration()
    source = part0_source(args)
    avg = burst_average(source, args.black_level, args.saturation, args.recompute)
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
    fit = bu.noise_model_from_burst(first_lin / g0[:, None, None], loo_lin, n)
    # b < 0 is not a variance: the read-noise floor is below what the bins resolve. The
    # denoiser uses b = 0 then (shot noise only); the fit itself is reported as measured.
    still_life_cal["noise"] = (fit["a"], max(fit["b"], 0.0))
    span = args.saturation - args.black_level
    K = fit["a"] * span
    K_sd = fit["a_sd"] * span
    read_e = np.sqrt(max(fit["b"], 0)) * span / K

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
        ("noise model b", f"{fit['b']:.2e}", f"± {fit['b_sd']:.1e}" + ("  (< 0: denoiser uses 0)" if fit["b"] < 0 else "")),
        ("conversion gain K = a span", f"{K:.3f} ± {K_sd:.3f}",
         f"DN/e-; ISO-scaled P1 {P1_K_ISO64 * iso / 64:.3f}"),
        ("read noise sqrt(b) span / K", f"{read_e:.2f}", "e-" + ("  (not resolved)" if fit["b"] <= 0 else ""))])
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
    scenes = pd.read_csv(SCENE_TABLE, dtype=str, keep_default_na=False).set_index("stem")
    lighting = scenes.loc[raw.stem, "lighting"] if raw.stem in scenes.index and scenes.loc[raw.stem, "lighting"] in \
        cal.LIGHTING_ROUNDS else STILL_LIFE_LIGHTING
    planes, _ = bu.load_rggb_planes_dn(raw)
    iso = int(meta.raw_metadata(raw).iso)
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
         "noise": (model["a"], model["b"]), "exposure": None, "sharpen": (isp.SHARPEN_SIGMA, isp.SHARPEN_AMOUNT)}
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
# Parts B-C: placeholders until each is implemented
# =============================================================================

def _not_yet(name):
    def run(args):
        announce(args, name.split(",")[0])
        print(f"  {name}: not implemented yet (see PROJECT2_TRACKER.md)")
        return {}
    return run


PARTS = {"calibration": run_calibration,
         "noise_iso": run_noise_iso,
         "part0": run_part0,
         "part_a": run_part_a,
         "part_b": _not_yet("Part B, learned denoiser"),
         "part_c": _not_yet("Part C, deployment and detector")}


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

    pa = p.add_argument_group("calibration and Part A options")
    pa.add_argument("--dark-frames", type=Path, default=DARK_FRAMES_DIR,
                    help=f"folder of per-ISO dark-frame folders (default: {DARK_FRAMES_DIR})")
    pa.add_argument("--linearity", type=Path, default=LINEARITY_DIR,
                    help=f"white flat-field pairs, current Lightroom profile (default: {LINEARITY_DIR})")
    pa.add_argument("--sample-scene", type=Path, default=SAMPLE_SCENE,
                    help=f"raw frame for the full-resolution run (default: {SAMPLE_SCENE})")
    pa.add_argument("--still-life-bursts", type=Path, default=STILL_LIFE_BURSTS,
                    help=f"--noise-iso, --data full: folder of the per-ISO burst folders (default: {STILL_LIFE_BURSTS})")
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
