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
    argv = ["--part0", "--output", str(out), "--results", str(results),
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
