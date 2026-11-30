"""EE 513 Project 2: an image signal processor from raw, with results written to results2.json.

    uv sync --group learning               # PyTorch, onnxruntime, torchmetrics (bare `uv sync` removes them)
    uv run python project2.py              # every implemented part (the one command)
    uv run python project2.py --part0      # only Part 0: demosaicing rescored on the averaged burst
    uv run python project2.py --help       # all options

Layout follows EE513_Project1/project1.py: defaults are named constants at the top, each part
is a run_* function that returns a dict of results2.json entries, and the entries are merged
and written once at the end through my_library.results, which refuses to write anything that
does not match misc/results2.template.json. --no-results computes and prints without writing.

Parts (PROJECT2_TRACKER.md tracks status):
    part0  Demosaicing scored against the 2x2 reference built from the AVERAGED burst
           (Week 1 / HW5 redone the way [Assignment] asks).
    part_a Classical pipeline and stage ablation.          (not yet implemented)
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

import my_library.burst as bu
import my_library.crop_figures as cf
import my_library.demosaic as dm
import my_library.image_metadata as meta
import my_library.latex_formatter as lf
import my_library.metrics as mt
import my_library.report as report
import my_library.results as res

DEFAULT_IMAGES = Path("images/iPhone16/Lightroom")
DEFAULT_OUTPUT = Path("output/project2")
PROJECT1_REPOSITORY_URL = "https://github.com/valefleur/EE513_Project1"
# Every input must come from the Project 1 camera (LensModel in the DNG).
EXPECTED_LENS = "iPhone 16 Pro Max back camera 6.765mm f/1.78"

# Raw levels MEASURED in Project 1 (results.json), not the file tags (black declared 528 DN).
BLACK_LEVEL_DN, BLACK_LEVEL_SD_DN = 527.45, 0.05
SATURATION_DN = 4095

# ---- Part 0: the still-life burst whose average is the demosaicing ground truth ----
# Change this one line to switch bursts. Sets of 20-25 frames exist at ISO 64, 80, 200, 1000
# and 2000; ISO 2000 is HW7's set. A lower ISO leaves less noise in the reference.
STILL_LIFE_BURSTS = DEFAULT_IMAGES / "Project2/Still-Life/stable"
DEMOSAIC_BURST_DIR = STILL_LIFE_BURSTS / "set3_ISO2000"
PSNR_PEAK = 1.0          # linear light normalized so black = 0 and saturation = 1
DEMOSAIC_MARGIN = 4      # px excluded on every side: twice the 2-px reach of the 5x5 MHC kernels (HW5)
CROP_SIZE = 96           # px, the magnified crop figure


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
        raise SystemExit(f"{paths[0]} is {lens!r}, not the Project 1 camera {expected_lens!r}. "
                         "Nothing was written. Use --expected-lens to override on purpose.")
    return lens


def burst_average(paths, black_level, saturation, cache, recompute=False):
    """Aligned four-plane average of a burst, cached in `cache` (.npz) so later runs skip it.

    The cache is used only if it was made from the same files with the same black level and
    saturation; otherwise (or with recompute=True) the burst is re-read, one frame at a time,
    through bu.average_burst_planes, and the cache is rewritten.

    Returns the dict from bu.average_burst_planes, plus "files" (list of file names).

    TODO: Consider whether or not to save a cached instance in the repo for easy grading.
    It would be a .npz of the averaged planes, shifts, and responses, but not the original frames.
    (Tracked in PROJECT2_TRACKER.md, Part 0.)
    """
    files = [Path(p).name for p in paths]
    if cache.exists() and not recompute:
        z = np.load(cache, allow_pickle=False)
        if list(z["files"]) == files and float(z["black"]) == black_level and float(z["sat"]) == saturation:
            print(f"  burst average loaded from cache {cache} (--recompute to rebuild)")
            out = {k: z[k] for k in ("mean", "mean_even", "mean_odd", "first", "shifts", "responses")}
            out.update(n=int(z["n"]), n_even=int(z["n_even"]), n_odd=int(z["n_odd"]), files=files)
            return out
    print(f"  reading and aligning {len(paths)} frames (one pass, one frame in memory) ...")
    out = bu.average_burst_planes(bu.load_rggb_planes(p, black_level, saturation)[0] for p in paths)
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
    out_dir = args.output / "part0"
    out_dir.mkdir(parents=True, exist_ok=True)
    burst_dir = Path(args.demosaic_burst)
    paths = sorted(meta.get_image_paths(burst_dir))[:args.max_frames]
    if len(paths) < 2:
        raise SystemExit(f"{burst_dir}: need at least two raw frames, found {len(paths)}")
    lens = check_lens(paths, args.expected_lens)
    isos = sorted({int(meta.raw_metadata(p).iso) for p in paths})

    avg = burst_average(paths, args.black_level, args.saturation,
                        out_dir / f"burst_average_{burst_dir.name}.npz", args.recompute)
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

    report.banner("PART", "0", "demosaicing against the 2x2 reference from the averaged burst")
    shifts = np.hypot(*avg["shifts"].T)
    report.say(f"burst {burst_dir}", indent=4, hang=4)
    report.say(f"camera {lens}, ISO {', '.join(map(str, isos))}", indent=4)
    report.key_values([
        ("frames averaged", f"{n}", f"half split {avg['n_even']} + {avg['n_odd']}"),
        ("largest shift", f"{shifts.max():.2f}", f"plane px (median {np.median(shifts[1:]):.2f})"),
        ("weakest phase-correlation peak", f"{np.nanmin(avg['responses']):.3f}",
         f"median {np.nanmedian(avg['responses']):.3f}; far below it = suspect"),
        ("alignment border cropped", f"{edge}", "plane px per side"),
        ("reference size", f"{reference.shape[1]} x {reference.shape[0]}", "px (W x H)"),
        ("noise in averaged reference", f"{sigma_avg:.2e}",
         f"linear = {sigma_avg * span:.2f} DN (MAD {sigma_avg_mad:.2e})"),
        ("noise in single-frame reference", f"{sigma_single:.2e}",
         f"linear = {sigma_single * span:.2f} DN (MAD {sigma_single_mad:.2e})"),
        ("single / averaged noise", f"{sigma_single / sigma_avg:.2f}", f"expect sqrt(N) = {np.sqrt(n):.2f}")])

    tiles = tuple(args.tiles)
    scores = {"averaged": score_demosaicers(reference, DEMOSAIC_MARGIN, tiles),
              "single frame": score_demosaicers(single, DEMOSAIC_MARGIN, tiles)}
    kernels = {"Bilinear": dm.bilinear_full_kernels(), "Malvar-He-Cutler": dm.mhc_full_kernels()}
    sigmas = {"averaged": sigma_avg, "single frame": sigma_single}

    report.banner("DELIVERABLE", "0", f"PSNR and SSIM vs. each reference, {DEMOSAIC_MARGIN}-px margin, "
                                      f"+/- scene-sampling sd over {tiles[0]} x {tiles[1]} tiles")
    rows, tex = [], [[] for _ in range(5)]
    for ref_name, sc in scores.items():
        for method in ("Bilinear", "Malvar-He-Cutler"):
            p, s = sc[method]["psnr"], sc[method]["ssim"]
            noise_share = dm.expected_noise_mse(kernels[method], sigmas[ref_name]) / p["mse"]
            rows.append([ref_name, method, report.pm(p["psnr"], p["sd"], 2), report.pm(s["ssim"], s["sd"], 4),
                         f"{100 * noise_share:.0f}%"])
            for col, val in zip(tex, [ref_name, method, lf.latex_pm(p["psnr"], p["sd"], 2),
                                      lf.latex_pm(s["ssim"], s["sd"], 4), f"{100 * noise_share:.0f}\\%"]):
                col.append(val)
        d, d_sd = sc["difference"]
        rows.append([ref_name, "MHC - bilinear", report.pm(d, d_sd, 2, signed=True), "", ""])
        rows.append(None)
        for col, val in zip(tex, [ref_name, "MHC $-$ bilinear", lf.latex_pm(d, d_sd, 2, signed=True), "", ""]):
            col.append(val)
    report.table(["reference", "method", "PSNR [dB]", "SSIM", "noise share of MSE"], rows[:-1], left=(0, 1))
    report.say("noise share = noise-only MSE predicted from the method's kernels and the reference's "
               "measured noise (dm.expected_noise_mse) / measured MSE. Near 0%: the score measures "
               "interpolation error. Large: it measures noise.", indent=4)

    latex_file = out_dir / "part0_demosaic_psnr_ssim.txt"
    lf.generate_table(tex, ["Reference", "Method", "PSNR (dB)", "SSIM", "Noise share of MSE"],
                      caption=f"Demosaicing scored against the 2 $\\times$ 2 quarter-resolution reference "
                              f"({reference.shape[1]} $\\times$ {reference.shape[0]}), re-mosaicked, built "
                              f"either from the mean of {n} aligned frames (ISO {', '.join(map(str, isos))}) "
                              f"or from frame 0 alone. Linear light, peak 1, all three channels, "
                              f"{DEMOSAIC_MARGIN}-px margin; MHC output not clipped. Uncertainties are "
                              f"the standard error over {tiles[0]} $\\times$ {tiles[1]} tiles (how much the "
                              f"number depends on scene content); the MHC $-$ bilinear difference is paired "
                              f"by tile. Noise share: noise-only MSE predicted from each method's kernels and "
                              f"the reference's measured noise, as a fraction of the measured MSE.",
                      output_path=str(latex_file), VERBOSE=False, align="llrrr", label="tab:part0_demosaic")
    print(f"    LaTeX for the report: {latex_file}")

    row, col = dm.busiest_crop(reference, CROP_SIZE)
    fig = out_dir / "part0_crop_busiest.png"
    av = scores["averaged"]
    cf.plot_crop_comparison(reference, av["Bilinear"]["image"], av["Malvar-He-Cutler"]["image"], row, col,
                            CROP_SIZE, str(fig), f"Part 0: averaged-burst reference ({n} frames)")
    print(f"    crop figure: {fig}")

    a_bil, a_mhc = av["Bilinear"], av["Malvar-He-Cutler"]
    # The demosaic_reference wording starts with the template's own example string
    # (misc/results2.template.json, Prof. McNames), then says which burst was used.
    return {
        "camera": lens,
        "project1_repository_url": PROJECT1_REPOSITORY_URL,
        "demosaic_reference": f"2x2 block quarter resolution of the averaged burst, re-mosaicked "
                              f"({n} aligned frames, ISO {', '.join(map(str, isos))}, {burst_dir.name})",
        "demosaic_reference_frames_averaged": int(n),
        "n_demosaic_test_images": 1,
        "demosaic_psnr_bilinear_db": res.pair(round(a_bil["psnr"]["psnr"], 3), round(a_bil["psnr"]["sd"], 3)),
        "demosaic_psnr_mhc_db": res.pair(round(a_mhc["psnr"]["psnr"], 3), round(a_mhc["psnr"]["sd"], 3)),
        "demosaic_ssim_bilinear": res.pair(round(a_bil["ssim"]["ssim"], 5), round(a_bil["ssim"]["sd"], 5)),
        "demosaic_ssim_mhc": res.pair(round(a_mhc["ssim"]["ssim"], 5), round(a_mhc["ssim"]["sd"], 5)),
    }


# =============================================================================
# Parts A-C: placeholders until each is implemented
# =============================================================================

def _not_yet(name):
    def run(args):
        print(f"  {name}: not implemented yet (see PROJECT2_TRACKER.md)")
        return {}
    return run


PARTS = {"part0": run_part0,
         "part_a": _not_yet("Part A, classical pipeline and ablation"),
         "part_b": _not_yet("Part B, learned denoiser"),
         "part_c": _not_yet("Part C, deployment and detector")}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_argument_group("parts (none given = all)")
    steps.add_argument("--part0", action="store_true", help="demosaicing vs. the averaged-burst reference")
    steps.add_argument("--part-a", dest="part_a", action="store_true", help="classical pipeline and ablation")
    steps.add_argument("--part-b", dest="part_b", action="store_true", help="learned denoiser")
    steps.add_argument("--part-c", dest="part_c", action="store_true", help="ONNX latency and detector")

    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"output folder (default: {DEFAULT_OUTPUT})")
    p.add_argument("--results", type=Path, default=res.RESULTS, help="results file (default: results2.json)")
    p.add_argument("--no-results", action="store_true", help="compute and print; do not write the results file")
    p.add_argument("--expected-lens", default=EXPECTED_LENS, help="LensModel every input must have ('any' disables)")
    p.add_argument("--black-level", type=float, default=BLACK_LEVEL_DN, help="black level in DN (Project 1)")
    p.add_argument("--saturation", type=float, default=SATURATION_DN, help="saturation in DN (Project 1)")

    p0 = p.add_argument_group("Part 0 options")
    p0.add_argument("--demosaic-burst", type=Path, default=DEMOSAIC_BURST_DIR,
                    help=f"burst folder for the reference (default: {DEMOSAIC_BURST_DIR})")
    p0.add_argument("--max-frames", type=int, default=None, help="use only the first N frames")
    p0.add_argument("--tiles", type=int, nargs=2, default=list(mt.DEFAULT_TILES), metavar=("ROWS", "COLS"),
                    help=f"tiles for the uncertainty (default: {mt.DEFAULT_TILES[0]} {mt.DEFAULT_TILES[1]})")
    p0.add_argument("--recompute", action="store_true", help="ignore the cached burst average")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    chosen = [name for name in PARTS if getattr(args, name)] or list(PARTS)
    entries = {}
    for name in chosen:
        print(f"\n=================== {name} ===================")
        entries.update(PARTS[name](args))

    if args.no_results:
        print(f"\n--no-results: {args.results} not written")
        results, _ = res.load(args.results)
        results.update(entries)
    else:
        results = res.update(entries, path=args.results)
        print(f"\nWrote {len(entries)} entries to {args.results}")
    res.print_todo(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
