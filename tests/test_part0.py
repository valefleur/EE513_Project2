"""Tests for Project 2 Part 0: the averaged-burst demosaicing reference and the metrics with
uncertainty. Each checks against a known-good implementation or an analytical prediction.
Run with:  uv run pytest tests/test_part0.py -q
"""
import json
import types

import cv2
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import my_library.burst as bu
import my_library.demosaic as dm
import my_library.linear_light as ll
import my_library.metrics as mt
import my_library.sample_data as sd
import project2
import psu_imaging as psu


def smooth_texture(shape, rng, sigma=3.0):
    """Band-limited random texture in [0.1, 0.9]. Keep sigma small: very smooth texture leaves
    phase correlation little high-frequency content and its sub-pixel estimate drifts."""
    t = gaussian_filter(rng.random(shape), sigma)
    t = (t - t.min()) / (t.max() - t.min())
    return 0.1 + 0.8 * t


# ---------------------------------------------------------------------------
# Planes and the quarter-resolution reference
# ---------------------------------------------------------------------------

def test_planes_to_rgb_matches_quarter_rgb():
    """Known-good: HW4's ll.quarter_rgb on the same RGGB mosaic."""
    m = np.random.default_rng(0).random((64, 96))
    expected = ll.quarter_rgb(m, dm.RGGB_PATTERN, dm.RGGB_DESC)
    np.testing.assert_allclose(bu.planes_to_rgb(bu.rggb_planes(m)), expected, rtol=0, atol=1e-15)


def test_rggb_planes_round_trip_through_mosaic_reference():
    """Re-mosaicking the reference puts each plane back on its own sites (G1 and G2 equal G)."""
    ref = np.random.default_rng(1).random((32, 48, 3))
    planes = bu.rggb_planes(dm.mosaic_reference(ref))
    np.testing.assert_array_equal(planes[0], ref[0::2, 0::2, 0])
    np.testing.assert_array_equal(planes[3], ref[1::2, 1::2, 2])


def test_rggb_planes_rejects_odd_size():
    with pytest.raises(ValueError):
        bu.rggb_planes(np.zeros((5, 4)))


# ---------------------------------------------------------------------------
# Averaging a shifted burst
# ---------------------------------------------------------------------------

def make_burst(n, sigma, shifts, shape=(256, 320), seed=3):
    """Four planes of one texture, frame k moved by shifts[k] (content right/down), plus noise."""
    rng = np.random.default_rng(seed)
    base = np.stack([smooth_texture(shape, rng, 1.5) for _ in range(4)]).astype(np.float32)
    frames = []
    for dx, dy in shifts[:n]:
        moved = np.stack([bu.undo_shift(p, -dx, -dy) for p in base])     # undo of -d moves by +d
        frames.append(moved + rng.normal(0, sigma, moved.shape).astype(np.float32))
    return base, frames


def test_average_burst_planes_recovers_shifts_and_scene():
    true = [(0, 0), (2, -1), (-3, 1), (1, 2), (0, -2), (-1, -1)]
    base, frames = make_burst(len(true), 0.01, true)
    avg = bu.average_burst_planes(iter(frames))
    np.testing.assert_allclose(avg["shifts"], true, atol=0.06)
    m = bu.valid_margin(avg["shifts"])
    inner = (slice(None), slice(m, -m), slice(m, -m))
    # Residual: noise sigma / sqrt(6) ~ 0.004 plus a little interpolation from small shift errors.
    assert np.abs(avg["mean"][inner] - base[inner]).std() < 0.01
    assert (avg["n"], avg["n_even"], avg["n_odd"]) == (6, 3, 3)
    np.testing.assert_array_equal(avg["first"], frames[0])


def test_half_split_sigma_matches_sigma_over_sqrt_n():
    """Analytical: the mean of N frames has noise sigma / sqrt(N); odd N checks the general formula."""
    rng = np.random.default_rng(4)
    sigma, n = 0.02, 21
    frames = rng.normal(0.5, sigma, (n, 200, 200))
    est_std, est_mad = bu.half_split_sigma(frames[0::2].mean(0), frames[1::2].mean(0), 11, 10)
    expected = sigma / np.sqrt(n)
    assert est_std == pytest.approx(expected, rel=0.02)
    assert est_mad == pytest.approx(expected, rel=0.03)


def test_average_burst_planes_needs_two_frames():
    with pytest.raises(ValueError):
        bu.average_burst_planes(iter([np.zeros((4, 8, 8))]))


# ---------------------------------------------------------------------------
# Metrics with uncertainty
# ---------------------------------------------------------------------------

def test_psnr_value_and_sd_match_analytic_for_white_noise():
    """Value: identical to dm.psnr. sd: for iid Gaussian errors the tile estimate should agree
    with dm.psnr_sampling_error, (10 / ln 10) sqrt(2 / n), within its own ~10% sampling error."""
    rng = np.random.default_rng(5)
    ref = rng.random((240, 320, 3))
    est = ref + rng.normal(0, 0.01, ref.shape)
    r = mt.psnr_with_uncertainty(est, ref, margin=0)
    assert r["psnr"] == dm.psnr(est, ref)
    assert r["sd"] == pytest.approx(dm.psnr_sampling_error(ref.size), rel=0.35)


def test_psnr_difference_is_exact_and_paired():
    """Both methods' errors are large in the same places (an error-amplitude map shared by
    a and b, as edges are for two demosaicers). The unpaired sds carry that content variation;
    the paired sd cancels it, since the per-tile ratio is 2 everywhere."""
    rng = np.random.default_rng(6)
    ref = rng.random((240, 320, 3))
    amp = np.linspace(0.2, 2.0, 320)[None, :, None] * np.ones_like(ref)
    a = mt.psnr_with_uncertainty(ref + amp * rng.normal(0, 0.01, ref.shape), ref)
    b = mt.psnr_with_uncertainty(ref + amp * rng.normal(0, 0.02, ref.shape), ref)
    d, d_sd = mt.psnr_difference(a, b)
    assert d == pytest.approx(a["psnr"] - b["psnr"])
    assert d == pytest.approx(20 * np.log10(2), abs=0.08)          # noise std ratio of 2
    assert d_sd < 0.2 * np.hypot(a["sd"], b["sd"])


def test_ssim_matches_analytic_for_noise_on_flat_field():
    """Flat reference c, estimate c + N(0, s^2): mu_x ~ mu_y and s_xy ~ 0, so
    SSIM ~ C2 / (s_y^2 + C2) with the Gaussian-weighted variance s_y^2 = s^2 (1 - sum w^2)."""
    rng = np.random.default_rng(7)
    s, c2 = 0.03, 0.03 ** 2
    ref = np.full((200, 200), 0.5)
    est = ref + rng.normal(0, s, ref.shape)
    g = cv2.getGaussianKernel(11, 1.5).ravel()
    expected = c2 / (s ** 2 * (1 - np.sum(g ** 2) ** 2) + c2)
    r = mt.ssim_with_uncertainty(est, ref, margin=8)
    assert r["ssim"] == pytest.approx(expected, abs=0.03)
    assert mt.ssim_with_uncertainty(ref, ref)["ssim"] == pytest.approx(1.0)


def test_tile_slices_are_equal_and_inside_margin():
    sl = mt.tile_slices((100, 130, 3), (3, 4), margin=5)
    sizes = {(r.stop - r.start, c.stop - c.start) for r, c in sl}
    assert len(sl) == 12 and sizes == {(30, 30)}
    assert min(r.start for r, _ in sl) == 5 and max(c.stop for _, c in sl) <= 125


# ---------------------------------------------------------------------------
# The reason for Part 0, on a synthetic scene with known truth
# ---------------------------------------------------------------------------

def test_averaging_the_reference_restores_mhc_over_bilinear():
    """Prof. McNames' Project 2 assignment ("Where ground truth comes from") warns that against a
    single-frame reference "you'll measure MHC as the worse of the two", because its gradient
    correction amplifies the reference's own noise; against an averaged reference the ranking
    is the true one. Lecture 7's synthetic scene (psu.build_scene), blurred by the
    lens model, with heavy noise in one frame and sigma / 5 after averaging 25."""
    rng = np.random.default_rng(8)
    scene = np.clip(psu.apply_lens(psu.build_scene(240, 320)), 0, 1)
    noisy = np.clip(scene + rng.normal(0, 0.04, scene.shape), 0, 1)
    averaged = np.clip(scene + rng.normal(0, 0.04 / 5, scene.shape), 0, 1)
    d_single, _ = project2.score_demosaicers(noisy, 4, (4, 4))["difference"]
    d_avg, d_avg_sd = project2.score_demosaicers(averaged, 4, (4, 4))["difference"]
    assert d_single < 0 < d_avg
    assert d_avg > 3 * d_avg_sd


# ---------------------------------------------------------------------------
# End to end: project2.py --part0 on a synthetic burst (no raw files needed)
# ---------------------------------------------------------------------------

def test_part0_end_to_end_writes_valid_results(tmp_path, monkeypatch):
    """Wiring check: file loading and the camera check are replaced by a synthetic burst;
    everything else (alignment, averaging, scoring, LaTeX, figure, results2.json) runs for real.
    A second run must load the cached average and give identical numbers."""
    true = [(0, 0), (1, 0), (0, -1), (-1, 1), (2, 1), (1, -2)]
    base, frames = make_burst(len(true), 0.01, true, shape=(256, 320))
    files = [tmp_path / f"F{k:02d}.dng" for k in range(len(true))]
    by_name = {p.name: f for p, f in zip(files, frames)}
    monkeypatch.setattr(project2.meta, "get_image_paths", lambda d: files)
    monkeypatch.setattr(project2, "check_lens", lambda paths, lens: "synthetic camera")
    monkeypatch.setattr(project2.meta, "raw_metadata", lambda p: types.SimpleNamespace(iso=2000))
    monkeypatch.setattr(project2.bu, "load_rggb_planes", lambda p, b, s: (by_name[p.name], "RGGB"))

    out, results = tmp_path / "out", tmp_path / "results2.json"
    argv = ["--part0", "--data", "full", "--output", str(out), "--results", str(results),
            "--demosaic-burst", str(tmp_path / "set_ISO2000")]
    assert project2.main(argv) == 0
    first = json.loads(results.read_text())
    assert first["demosaic_reference_frames_averaged"] == len(true)
    assert first["demosaic_psnr_mhc_db"][1] > 0 and first["demosaic_ssim_bilinear"][0] <= 1
    assert (out / "part0" / "part0_demosaic_psnr_ssim.txt").exists()
    assert (out / "part0" / "part0_crop_busiest.png").exists()

    monkeypatch.setattr(project2.bu, "load_rggb_planes", lambda *a: pytest.fail("cache not used"))
    assert project2.main(argv) == 0
    assert json.loads(results.read_text()) == first


# ---------------------------------------------------------------------------
# Committed sample data: crop phase, round trip, and the default (sample) run
# ---------------------------------------------------------------------------

def color_coded_mosaic(pattern, shape=(40, 60)):
    """Mosaic whose every site holds its own color's code: R = 1, G = 2, B = 3."""
    code = {"R": 1, "G": 2, "B": 3}
    tile = np.array([[code[pattern[0]], code[pattern[1]]], [code[pattern[2]], code[pattern[3]]]], np.uint16)
    return np.tile(tile, (shape[0] // 2, shape[1] // 2))


@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GRBG", "GBRG"])
def test_crop_mosaic_rggb_is_rggb_for_every_camera_pattern(pattern):
    """Whatever the camera's tile, the crop's planes must be R, G, G, B: checked on a mosaic
    whose values name their own color, so a phase error cannot hide."""
    crop = sd.crop_mosaic_rggb(color_coded_mosaic(pattern), pattern, 3, 5, 16)
    planes = bu.rggb_planes(crop)
    assert crop.shape == (16, 16)
    assert [int(np.unique(p)[0]) for p in planes] == [1, 2, 2, 3]
    assert all(np.unique(p).size == 1 for p in planes)


def test_crop_matches_the_same_plane_pixels_of_the_full_frame():
    """Plane pixel (i, j) of the crop is plane pixel (i + row, j + col) of the full mosaic."""
    m = np.random.default_rng(9).integers(0, 4096, (64, 80)).astype(np.uint16)
    crop = sd.crop_mosaic_rggb(m, "BGGR", 4, 6, 20)
    full = bu.rggb_planes(dm.align_to_rggb(m, dm.rggb_offset("BGGR")))
    np.testing.assert_array_equal(bu.rggb_planes(crop), full[:, 4:14, 6:16])


def test_crop_that_does_not_fit_or_is_odd_is_refused():
    with pytest.raises(ValueError):
        sd.crop_mosaic_rggb(np.zeros((32, 32)), "RGGB", 10, 0, 16)
    with pytest.raises(ValueError):
        sd.crop_mosaic_rggb(np.zeros((32, 32)), "RGGB", 0, 0, 15)


def test_burst_sample_round_trip(tmp_path):
    stack = np.random.default_rng(10).integers(0, 4096, (3, 8, 8)).astype(np.uint16)
    info = {"cfa_pattern": "RGGB", "files": ["a", "b", "c"]}
    sd.save_burst_sample(stack, info, tmp_path / "s.npy")
    back, back_info = sd.load_burst_sample(tmp_path / "s.npy")
    np.testing.assert_array_equal(back, stack)
    assert back.dtype == np.uint16 and back_info == info


def planes_to_mosaic_dn(planes, black=527.45, saturation=4095):
    """Inverse of mosaic_to_rggb_planes for an RGGB mosaic: interleave and convert to DN."""
    _, h, w = planes.shape
    m = np.empty((2 * h, 2 * w))
    m[0::2, 0::2], m[0::2, 1::2], m[1::2, 0::2], m[1::2, 1::2] = planes
    return np.clip(np.round(black + m * (saturation - black)), 0, 65535).astype(np.uint16)


def test_mosaic_to_rggb_planes_inverts_the_dn_conversion():
    planes = np.random.default_rng(11).random((4, 12, 16)).astype(np.float32)
    back = bu.mosaic_to_rggb_planes(planes_to_mosaic_dn(planes), "RGGB", 527.45, 4095)
    np.testing.assert_allclose(back, planes, atol=0.5 / (4095 - 527.45))      # DN rounding only


def test_default_run_uses_the_committed_sample_and_leaves_results2_alone(tmp_path):
    """The one-command reproduction: --data sample (the default) on a synthetic 512 x 512, 6-frame
    crop. Writes its results under the output folder, never to the repository's results2.json."""
    true = [(0, 0), (1, 0), (0, -1), (-1, 1), (2, 1), (1, -2)]
    _, frames = make_burst(len(true), 0.01, true, shape=(256, 256))
    stack = np.stack([planes_to_mosaic_dn(np.clip(f, 0, 1)) for f in frames])
    burst = tmp_path / "sample.npy"
    sd.save_burst_sample(stack, {"cfa_pattern": "RGGB", "files": [f"F{k}" for k in range(len(true))],
                                 "lens_model": "synthetic", "iso": 2000, "source_dir": "synthetic"}, burst)
    out = tmp_path / "out"
    repo_results = project2.res.RESULTS.read_text() if project2.res.RESULTS.exists() else None
    assert project2.main(["--part0", "--sample-burst", str(burst), "--output", str(out),
                          "--expected-lens", "any"]) == 0
    written = json.loads((out / "results2.json").read_text())
    assert written["demosaic_reference_frames_averaged"] == len(true)
    assert (project2.res.RESULTS.read_text() if project2.res.RESULTS.exists() else None) == repo_results


def test_export_burst_crop_picks_a_detailed_unclipped_window(monkeypatch):
    """export_burst_crop on fake BGGR raw files (rawpy and the metadata readers are replaced):
    the detail lives in one corner, a clipped block sits in the other, and the chosen window must
    land on the detail and be RGGB."""
    rng = np.random.default_rng(12)
    h, w = 200, 240
    planes = np.full((4, h // 2, w // 2), 0.2)
    planes[:, 10:60, 10:60] += 0.5 * gaussian_filter(rng.random((50, 50)), 1.0)    # detail, top left
    planes[:, 70:95, 80:115] = 1.5                                                  # clipped, bottom right
    rggb = planes_to_mosaic_dn(planes)
    bggr = np.zeros((h, w), np.uint16)
    bggr[1:, 1:] = rggb[:-1, :-1]                     # shift by one site: the same scene as BGGR

    class FakeRaw:
        raw_image_visible, color_desc, raw_pattern = bggr, b"RGBG", np.array([[2, 1], [3, 0]])
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(sd.rawpy, "imread", lambda p: FakeRaw())
    monkeypatch.setattr(sd.meta, "raw_metadata", lambda p: types.SimpleNamespace(
        iso=2000, exposure_s=0.01, black_levels=[528] * 4, white_level=4095))
    monkeypatch.setattr(sd.meta, "camera_identity", lambda p: {"lens_model": "synthetic"})
    stack, info = sd.export_burst_crop(["a.dng", "b.dng"], 64, 527.45, 4095, margin=4)
    r, c = info["origin_plane_row_col"]
    assert stack.shape == (2, 64, 64) and stack.dtype == np.uint16
    assert info["camera_cfa_pattern"] == "BGGR" and info["cfa_pattern"] == "RGGB"
    assert r + 32 <= 70 or c + 32 <= 80                # avoids the clipped block
    assert 0 <= r <= 60 and 0 <= c <= 60               # overlaps the detailed corner
    np.testing.assert_array_equal(bu.rggb_planes(stack[0]), bu.rggb_planes(rggb)[:, r:r + 32, c:c + 32])


def test_cosite_reference_moves_r_and_b_to_the_block_center():
    """A band-limited scene sampled at the four Bayer sites: after co-siting, R and B equal the
    scene at the block center (where G's two sites are centered), away from the padded edges."""
    h = w = 128                                                     # mosaic
    f = lambda y, x: 0.5 + 0.2 * np.sin(2 * np.pi * 3 * x / w + 0.3) + 0.15 * np.cos(2 * np.pi * 5 * y / h)
    yy, xx = np.mgrid[0:h // 2, 0:w // 2] * 2.0
    planes = np.stack([f(yy, xx), f(yy, xx + 1), f(yy + 1, xx), f(yy + 1, xx + 1)])
    ref = bu.planes_to_rgb(planes)
    out = bu.cosite_reference(ref)
    center = f(yy + 0.5, xx + 0.5)
    inner = (slice(12, -12), slice(12, -12))
    assert np.abs(ref[..., 0] - center)[inner].max() > 0.02          # before: R is off-center
    np.testing.assert_allclose(out[..., 0][inner], center[inner], atol=2e-3)
    np.testing.assert_allclose(out[..., 2][inner], center[inner], atol=2e-3)
    np.testing.assert_array_equal(out[..., 1], ref[..., 1])
    # All-pass: white noise keeps its variance.
    noise = np.random.default_rng(0).normal(0, 1, (256, 256, 3))
    assert bu.cosite_reference(noise)[..., 0].std() == pytest.approx(1.0, rel=0.02)


def test_truth_noise_scales_as_one_over_the_frames_in_the_truth():
    """Raw residual noise of the leave-one-out truth = sigma / sqrt(n - 1); the display ceiling
    rises by 10 log10 of the ratio of frame counts (first order, same pipeline)."""
    rng = np.random.default_rng(4)
    sigma, shape = 0.01, (4, 96, 96)
    args = types.SimpleNamespace(black_level=527.45, saturation=4095.0, tiles=[2, 2])
    cal = {"black": np.full(4, 527.45), "saturation": 4095.0, "defects": None, "shading": None,
           "wb_gains": np.ones(3), "A": np.eye(3), "exposure": 1.0, "sharpen": (1.0, 0.6)}
    crop = (slice(None), slice(None), slice(None))
    out = {}
    for n in (7, 15):
        frames = [0.3 + rng.normal(0, sigma, shape) for _ in range(n)]
        avg = {"mean_even": np.mean(frames[0::2], axis=0), "mean_odd": np.mean(frames[1::2], axis=0),
               "n_even": len(frames[0::2]), "n_odd": len(frames[1::2])}
        out[n] = project2.truth_noise(avg, crop, frames[0], cal, args, 4)
        span = args.saturation - args.black_level
        assert out[n]["raw_dn"] == pytest.approx(sigma * span / np.sqrt(n - 1), rel=0.06)
    assert out[15]["ceiling_db"] - out[7]["ceiling_db"] == pytest.approx(10 * np.log10(14 / 6), abs=0.3)

