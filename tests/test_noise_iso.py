"""Tests for my_library/noise_iso.py (review R1): neighbor correlation and K from block means,
against analytic results for white and for spatially filtered Poisson-Gaussian bursts, plus the
DNG tag reader and the sample run of `project2.py --noise-iso`.
Run with:  uv run pytest tests/test_noise_iso.py -q
"""
import numpy as np
import pytest
import tifffile
from scipy.ndimage import correlate

import my_library.burst as bu
import my_library.noise_iso as nx
import project2

SPAN = 3567.55
K_TRUE, READ_DN = 2.0, 3.0                   # DN/e-, DN
A_TRUE, B_TRUE = K_TRUE / SPAN, (READ_DN / SPAN) ** 2
BINOMIAL = np.outer([1, 2, 1], [1, 2, 1]) / 16.0      # in-camera smoothing stand-in, sum 1


def poisson_gaussian_burst(n=8, size=1024, kernel=None, seed=0):
    """n frames of a smooth ramp (0.05..0.8 of full scale) with Poisson-Gaussian noise in
    linear units, optionally filtered by `kernel` on the mosaic (the same for every frame).
    Returns (frame 0 planes, leave-one-out mean planes)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.05, 0.8, size)[None, :] * np.ones((size, 1))
    frames = []
    for _ in range(n):
        f = rng.poisson(x * SPAN / K_TRUE) * K_TRUE / SPAN + rng.normal(0, READ_DN / SPAN, x.shape)
        if kernel is not None:
            f = correlate(f, kernel, mode="reflect")
        frames.append(bu.rggb_planes(f))
    first = frames[0]
    return first, np.mean(frames[1:], axis=0)


def filtered_block_factor(kernel, k):
    """Analytic k^2 var(block mean) / sigma_w^2 for noise h * w: sum_D c(D) (1-|Dr|/k)(1-|Dc|/k),
    c the autocorrelation of h (module docstring of noise_iso)."""
    c = correlate(np.pad(kernel, kernel.shape[0]), kernel, mode="constant")
    r = np.arange(c.shape[0]) - c.shape[0] // 2
    w = np.clip(1 - np.abs(r) / k, 0, None)
    return float(np.sum(c * np.outer(w, w)))


def test_white_noise_gives_the_true_k_at_every_block_size_and_no_correlation():
    first, loo = poisson_gaussian_burst()
    w = nx.noise_whiteness(first, loo, 8, SPAN)
    for r in w["blocks"].itertuples():
        assert r.K == pytest.approx(K_TRUE, rel=0.06), f"k = {r.k}"
    for lag, (rho, se, _) in w["rho"].items():
        assert abs(rho) < 4 * se, lag
    assert w["k_ratio"] == pytest.approx(1.0, abs=0.08)


def test_filtered_noise_lowers_k_per_pixel_by_sum_h2_and_block_means_recover_it():
    first, loo = poisson_gaussian_burst(kernel=BINOMIAL)
    w = nx.noise_whiteness(first, loo, 8, SPAN)
    t = w["blocks"].set_index("k")
    sum_h2 = float(np.sum(BINOMIAL ** 2))                         # 0.1406
    assert t.loc[1, "K"] == pytest.approx(K_TRUE * sum_h2, rel=0.08)
    for k in (2, 4, 8, 16):
        assert t.loc[k, "K"] == pytest.approx(K_TRUE * filtered_block_factor(BINOMIAL, k), rel=0.08), f"k = {k}"
    assert t.loc[16, "K"] > 0.85 * K_TRUE                      # analytic factor 0.91 at k = 16
    # Lag-1 correlation of binomial-filtered noise: (4/6) along a row or column, (4/6)^2 diagonal.
    assert w["rho"][(0, 1)][0] == pytest.approx(2 / 3, abs=0.03)
    assert w["rho"][(1, 0)][0] == pytest.approx(2 / 3, abs=0.03)
    assert w["rho"][(1, 1)][0] == pytest.approx(4 / 9, abs=0.03)


def test_a_brighter_frame_0_is_matched_before_differencing():
    first, loo = poisson_gaussian_burst()
    bright = first * 1.015                                      # outdoor light drifted 1.5% for frame 0
    assert nx.frame_gains(bright, loo) == pytest.approx(np.full(4, 1.015), abs=1e-3)
    w = nx.noise_whiteness(bright, loo, 8, SPAN)
    # Matched, frame 0's noise is scaled by 1/1.015 and the loo noise not, so K sits within
    # 1.5% of the truth at every block size.
    for r in w["blocks"].itertuples():
        assert r.K == pytest.approx(K_TRUE, rel=0.07), f"k = {r.k}"


def test_lag_correlation_ignores_a_few_huge_outliers():
    rng = np.random.default_rng(1)
    d = rng.normal(0, 1, (400, 400))
    d[::37, ::41] = 1e4                                         # stand-ins for edges alignment left behind
    rho, se, _ = nx.lag_correlation(d, (0, 1))
    assert abs(rho) < 4 * se


def test_block_means_match_a_direct_loop():
    a = np.arange(7 * 9, dtype=float).reshape(7, 9)
    m = nx.block_means(a, 2)
    assert m.shape == (3, 4)
    assert m[1, 2] == pytest.approx(a[2:4, 4:6].mean())


def test_vendor_noise_reads_noise_profile_and_baseline_exposure(tmp_path):
    path = tmp_path / "fake.dng"
    tifffile.imwrite(path, np.zeros((4, 4), np.uint16),
                     extratags=[(51041, 12, 2, (8.858e-5, 9.874e-7), True), (50730, 10, 1, (-1, 2), True)])
    v = nx.vendor_noise(path, SPAN)
    assert v["K_vendor"] == pytest.approx(8.858e-5 * SPAN)
    assert v["read_vendor_e"] == pytest.approx(np.sqrt(9.874e-7) / 8.858e-5)
    assert v["baseline_ev"] == pytest.approx(-0.5)
    empty = tmp_path / "none.dng"
    tifffile.imwrite(empty, np.zeros((4, 4), np.uint16))
    assert nx.vendor_noise(empty, SPAN) == {"K_vendor": None, "read_vendor_e": None, "baseline_ev": None}


def test_noise_iso_runs_on_the_committed_sample(tmp_path):
    if not project2.SAMPLE_BURST.exists():
        pytest.skip("committed sample not present")
    project2.main(["--noise-iso", "--output", str(tmp_path), "--no-results"])
    out = tmp_path / "noise_iso"
    assert (out / "noise_iso.csv").exists() and (out / "noise_iso.txt").exists()
    assert (out / "noise_iso_K_vs_iso.png").exists()
