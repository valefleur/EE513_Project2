"""Tests for my_library/learned.py (Part B). Each checks against an analytic result, a known
case, or the classical denoiser on synthetic data with known truth.
Run with:  uv run pytest tests/test_learned.py -q   (needs the 'learning' group)
"""
import json
import time
import types
import cv2
import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

torch = pytest.importorskip("torch")

import my_library.burst as bu
import my_library.denoiser as dn
import my_library.isp as isp
import my_library.learned as lrn
import my_library.sample_data as sd
import project2

A, B = 2.2e-3, 3e-6       # ISO-2000-like noise model, linear units


class FakeLPIPS:
    """A stand-in for torchmetrics' LPIPS (no weights, no download) that fails like AlexNet on
    inputs below LPIPS_MIN_SIDE and otherwise scores the mean absolute difference."""
    def __init__(self, **kw): pass
    def to(self, device): return self
    def reset(self): pass
    def __call__(self, x, y):
        assert min(x.shape[-2:]) >= 31, "AlexNet would fail here"      # its own limit, not the module's
        return torch.mean(torch.abs(x - y))


def texture(shape, rng, sigma=2.0, lo=0.05, hi=0.7):
    t = gaussian_filter(rng.random(shape), sigma)
    return (lo + (hi - lo) * (t - t.min()) / (t.max() - t.min())).astype(np.float32)


# ---------------------------------------------------------------------------
# Domain, noise, data
# ---------------------------------------------------------------------------

def test_stabilize_round_trip_with_gains():
    x = np.random.default_rng(0).uniform(0.01, 0.9, (4, 8, 8)).astype(np.float32)
    g = np.array([2.0, 1.0, 1.0, 1.5], np.float32).reshape(4, 1, 1)
    u, a2, b2 = lrn.stabilize(x * g, A, B, g)
    np.testing.assert_allclose(lrn.unstabilize(u, a2, b2), x * g, rtol=1e-5)


def test_poisson_gaussian_has_the_model_mean_and_variance():
    """Analytic: mean x, variance a x + b (below the saturation cap)."""
    rng = np.random.default_rng(1)
    for level in (0.05, 0.3, 0.6):
        y = lrn.poisson_gaussian(np.full(400_000, level), A, B, rng)
        assert y.mean() == pytest.approx(level, rel=0.003)
        assert y.var() == pytest.approx(A * level + B, rel=0.02)


def test_sampler_gives_unit_noise_in_the_network_domain():
    """On a flat clean image the input - target difference has sd 1 / VST_UNIT at every level."""
    flat = [np.full((4, 128, 128), 0.3, np.float32)]
    levels = pd.DataFrame({"iso": [200, 2000], "a": [3e-4, A], "b": [1e-6, B]})
    x, y = lrn.make_sampler(flat, levels)(np.random.default_rng(2), 64, 32)
    assert x.shape == y.shape == (64, 4, 32, 32) and x.dtype == np.float32
    assert np.std(y - x) == pytest.approx(1 / lrn.VST_UNIT, rel=0.03)


def test_bin_planes_quarters_white_noise_variance():
    """Analytic: the mean of 2 x 2 independent pixels has 1/4 of their variance."""
    noise = np.random.default_rng(3).normal(0, 1, (4, 400, 400)).astype(np.float32)
    binned = lrn.bin_planes(noise, 2)
    assert binned.shape == (4, 200, 200)
    assert binned.var() == pytest.approx(0.25, rel=0.02)


def test_four_channel_dncnn_shape_and_parameter_count():
    """The HW7 network with c_io = 4: same height and width out; parameters match the formula."""
    net = dn.build_denoiser(lrn.DEPTH, lrn.CHANNELS, 0, c_io=4)
    assert net(torch.zeros(2, 4, 20, 24)).shape == (2, 4, 20, 24)
    assert dn.num_params(net) == dn.dncnn_params(lrn.DEPTH, lrn.CHANNELS, c_io=4)
    assert dn.num_params(dn.SmallDnCNN(6, 32)) == dn.dncnn_params(6, 32)          # HW7 default unchanged


def test_short_training_beats_the_noisy_input_and_save_load_round_trips(tmp_path):
    """A brief run (300 steps) on synthetic clean textures must already cut the error on fresh
    noise well below the input's (measured 0.45x; 120 tiny steps gave only 0.98x), and a saved
    model must give the same output after loading."""
    rng = np.random.default_rng(4)
    cleans = [np.stack([texture((96, 96), rng, 3.0) for _ in range(4)]) for _ in range(2)]
    levels = pd.DataFrame({"iso": [2000], "a": [A], "b": [B]})
    net, info = lrn.train(cleans, levels, steps=300, batch=16, patch=32)      # ~20 s on one CPU thread
    assert info["losses"][-20:].mean() < info["losses"][:20].mean()
    truth = np.stack([texture((64, 64), rng, 3.0) for _ in range(4)])
    noisy = lrn.poisson_gaussian(truth, A, B, rng).astype(np.float32)
    out = lrn.learned_denoise_planes(noisy, A, B, net=net)
    assert np.mean((out - truth) ** 2) < 0.7 * np.mean((noisy - truth) ** 2)    # measured: 0.45
    lrn.save_model(net, tmp_path / "m.pt", {"depth": lrn.DEPTH, "channels": lrn.CHANNELS, "c_io": 4})
    back, meta = lrn.load_model(tmp_path / "m.pt")
    np.testing.assert_allclose(lrn.learned_denoise_planes(noisy, A, B, net=back), out, atol=1e-6)


# ---------------------------------------------------------------------------
# Real-pair construction
# ---------------------------------------------------------------------------

def synthetic_stack(n=10, seed=5, drift=None):
    rng = np.random.default_rng(seed)
    scene = np.stack([texture((80, 96), rng) for _ in range(4)])
    frames = [lrn.poisson_gaussian(scene, A, B, rng) for _ in range(n)]
    if drift is not None:
        frames[0] = frames[0] * drift
    return scene, np.stack(frames).astype(np.float32)


def test_burst_pairs_keep_model_and_scored_frames_apart():
    """Without raw frames (--no-shift-truth): truth for frame k is exactly the mean of the other
    frames; the last frame (noise model) is never scored; the model's a is recovered."""
    _, stack = synthetic_stack()
    bp = lrn.burst_pairs(stack, n_test=4)
    assert [p["frame"] for p in bp["pairs"]] == [0, 1, 2, 3]
    others = np.delete(stack, 2, axis=0).mean(0)
    np.testing.assert_allclose(bp["pairs"][2]["truth"], others, rtol=1e-5)
    assert bp["model"]["a"] == pytest.approx(A, rel=0.08)
    with pytest.raises(ValueError):
        lrn.burst_pairs(stack[:5], n_test=4)


def test_burst_pairs_divide_out_a_brightness_drift():
    _, stack = synthetic_stack(drift=1.02)
    p0 = lrn.burst_pairs(stack)["pairs"][0]
    np.testing.assert_allclose(p0["gain"], 1.02, atol=0.003)
    assert abs(p0["noisy"].mean() / p0["truth"].mean() - 1) < 0.002


def test_reference_residual_noise_is_sigma_over_sqrt_n_minus_1():
    """Analytic: flat scene, white noise of sd s: the mean of the other N - 1 frames has s / sqrt(N - 1)."""
    rng = np.random.default_rng(6)
    stack = rng.normal(0.4, 0.02, (17, 4, 120, 120))
    s_std, s_mad = lrn.reference_residual_noise(stack, 0)
    assert s_std == pytest.approx(0.02 / 4, rel=0.03)
    assert s_mad == pytest.approx(0.02 / 4, rel=0.04)


# ---------------------------------------------------------------------------
# Detail verdict and crop search
# ---------------------------------------------------------------------------

def test_detail_verdict_tells_fabricated_from_erased_from_faithful():
    rng = np.random.default_rng(7)
    truth = np.stack([texture((96, 96), rng, 1.5) for _ in range(3)], -1)
    assert lrn.detail_verdict(truth, truth)["verdict"] == "faithful"
    blurred = gaussian_filter(truth, (2, 2, 0))
    assert lrn.detail_verdict(blurred, truth)["verdict"] == "erased"
    invented = truth + 0.08 * rng.standard_normal(truth.shape)
    v = lrn.detail_verdict(invented, truth)
    assert v["verdict"] == "fabricated" and v["energy_ratio"] > 1.1


def test_worst_window_finds_where_one_method_is_worse():
    err_a, err_b = np.zeros((60, 80, 3)), np.zeros((60, 80, 3))
    err_a[30:40, 50:60] = 1.0
    assert lrn.worst_window(err_a, err_b, 10) == (30, 50)


# ---------------------------------------------------------------------------
# End to end: project2.py --part-b on a synthetic sample, without raw files
# ---------------------------------------------------------------------------

def test_part_b_end_to_end_on_a_synthetic_sample(tmp_path, monkeypatch, capsys):
    """A 10-frame Poisson-Gaussian burst saved like sample_data/, a synthetic clean scene in place
    of the committed DNG, an empty calibration folder: Part B trains briefly, scores 4 held-out
    pairs, writes its tables, figures and results, and never touches the committed model path.
    LPIPS is the stand-in, so this path runs everywhere (it once ran only where the real weights
    could download, and crashed there on tiles too small for AlexNet)."""
    monkeypatch.setattr(project2.cal, "CAL_DIR", tmp_path / "no_calibration")
    monkeypatch.setattr(lrn, "LearnedPerceptualImagePatchSimilarity", FakeLPIPS)
    rng = np.random.default_rng(8)
    scene = np.stack([texture((128, 128), rng, 2.0) for _ in range(4)])
    black, span = 527.45, 4095 - 527.45
    frames = [bu.planes_to_mosaic(np.clip(black + lrn.poisson_gaussian(scene, A, B, rng) * span, 0, 4095))
              .round().astype(np.uint16) for _ in range(10)]
    burst = tmp_path / "burst.npy"
    sd.save_burst_sample(np.stack(frames), {"cfa_pattern": "RGGB", "files": [f"F{k}" for k in range(10)],
                                            "lens_model": "synthetic", "iso": 2000, "source_dir": "synthetic",
                                            "origin_plane_row_col": [0, 0], "camera_cfa_pattern": "RGGB",
                                            "full_frame_shape": [256, 256]}, burst)
    clean = np.stack([texture((200, 200), rng, 2.0) for _ in range(4)])
    monkeypatch.setattr(project2.lrn, "clean_planes_from_raw", lambda *a, **k: (clean, 64))
    out, model = tmp_path / "out", tmp_path / "models" / "m.pt"
    assert project2.main(["--part-b", "--sample-burst", str(burst), "--output", str(out), "--expected-lens", "any",
                          "--train-steps", "30", "--model", str(model), "--n2n-model", str(tmp_path / "none.pt")]) == 0
    summary = pd.read_csv(out / "partB" / "partB_summary.csv")
    assert set(summary.method) == {"noisy", "NLM", "DnCNN", "DnCNN - NLM"}    # no N2N unless asked or committed
    for name in ("partB_denoise.txt", "partB_scores.csv", "partB_training_loss.png", "partB_runtime.csv",
                 "partB_crop_dncnn_loses.png", "partB_crop_dncnn_wins.png", "partB_dncnn.pt"):
        assert (out / "partB" / name).exists(), name
    assert not model.exists()                              # sample runs never write the committed model
    written = json.loads((out / "results2.json").read_text())
    assert written["denoise_test_iso"] == 2000 and written["n_denoise_test_pairs"] == 4
    assert written["learned_model_parameters"] == dn.dncnn_params(lrn.DEPTH, lrn.CHANNELS, c_io=4)
    assert written["training_noise_levels_iso"] == [2000]
    assert written["perceptual_classical"][0] > 0 and written["perceptual_learned"][0] > 0
    assert "characters wide" not in capsys.readouterr().err          # every table fits WIDTH


# ---------------------------------------------------------------------------
# LPIPS tiles (regression: tiles under 31 px crashed AlexNet on a real machine)
# ---------------------------------------------------------------------------

def test_alexnet_needs_31_px_through_lpips_third_slice():
    """Known-good: torchvision's AlexNet layers (no weights needed) up to the max-pool that opens
    LPIPS's third feature slice. 31 px is the smallest side that survives; 30 px fails, as the
    synthetic end-to-end test's ~29 px tiles did."""
    tv = pytest.importorskip("torchvision")
    features = tv.models.alexnet(weights=None).features[:6].eval()
    with torch.no_grad():
        features(torch.zeros(1, 3, lrn.LPIPS_MIN_SIDE, lrn.LPIPS_MIN_SIDE))
        with pytest.raises(RuntimeError):
            features(torch.zeros(1, 3, lrn.LPIPS_MIN_SIDE - 1, lrn.LPIPS_MIN_SIDE - 1))


def test_lpips_slices_coarsen_the_grid_to_a_minimum_tile():
    side = lambda sl: (sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
    small = lrn.lpips_slices((256, 252, 3), (6, 8), 8)                      # the end-to-end test's image
    assert small and all(min(side(sl)) >= lrn.LPIPS_TILE for sl in small)
    big = lrn.lpips_slices((1024, 1024, 3), (6, 8), 8)                      # the full run's crops: unchanged
    assert len(big) == 48
    assert lrn.lpips_slices((40, 40, 3), (6, 8), 8) == []                  # no valid tile at all


def test_lpips_tiles_refuses_small_tiles_and_scores_valid_ones(monkeypatch):
    """Small tiles are refused before they reach AlexNet; valid ones are scored."""
    monkeypatch.setattr(lrn, "LearnedPerceptualImagePatchSimilarity", FakeLPIPS)
    rng = np.random.default_rng(9)
    img, ref = rng.random((256, 252, 3)).astype(np.float32), rng.random((256, 252, 3)).astype(np.float32)
    good = lrn.lpips_slices(img.shape, (6, 8), 8)
    scores = lrn.lpips_tiles(img, ref, good)
    assert scores.shape == (len(good),) and np.all(scores > 0)
    with pytest.raises(ValueError, match="at least"):
        lrn.lpips_tiles(img, ref, project2.mt.tile_slices(img.shape, (6, 8), 8))
    assert lrn.lpips_tiles(img, ref, []) is None


# ---------------------------------------------------------------------------
# Runtime metrics
# ---------------------------------------------------------------------------

def test_training_reports_progress_time_apart():
    rng = np.random.default_rng(11)
    cleans = [np.stack([texture((64, 64), rng) for _ in range(4)])]
    levels = pd.DataFrame({"iso": [2000], "a": [A], "b": [B]})
    _, info = lrn.train(cleans, levels, steps=5, batch=2, patch=16, progress=lambda s, l: time.sleep(0.02))
    assert 0.1 <= info["progress_seconds"] <= info["seconds"]


def test_runtime_summary_leaves_out_the_first_call(tmp_path, capsys):
    scores = pd.DataFrame({"method": ["NLM"] * 3 + ["DnCNN"] * 3 + ["noisy"],
                           "seconds": [0.1, 0.2, 0.2, 2.0, 0.05, 0.07, None], "megapixels": [0.5] * 7})
    project2.runtime_summary(scores, "cpu", tmp_path)
    rt = pd.read_csv(tmp_path / "partB_runtime.csv").set_index("method")
    assert rt.loc["DnCNN", "first_ms"] == pytest.approx(2000) and rt.loc["DnCNN", "median_ms"] == pytest.approx(60)
    assert rt.loc["NLM", "ms_per_megapixel"] == pytest.approx(400)
    assert "resident" in capsys.readouterr().out


def test_offline_lpips_is_tried_once(monkeypatch):
    calls = []
    class Offline:
        def __init__(self, **kw):
            calls.append(1)
            raise OSError("no network")
    monkeypatch.setattr(lrn, "LearnedPerceptualImagePatchSimilarity", Offline)
    monkeypatch.setattr(lrn, "_LPIPS_FAILED", False)
    img = np.zeros((128, 128, 3), np.float32)
    sl = lrn.lpips_slices(img.shape, (2, 2), 0)
    assert lrn.lpips_tiles(img, img, sl) is None and lrn.lpips_tiles(img, img, sl) is None
    assert len(calls) == 1


def test_shifting_the_truth_keeps_the_fit_frame_unwarped_and_k_unbiased():
    """Review R1. A burst whose frames are really shifted by 0.3 px: resampling the noise-model
    frame quiets its noise by ((1-f)^2 + f^2)^2 = 0.34 (both axes), so K reads that low; fitting
    on frame 0 (never resampled) recovers the true a, and the scored frames 1..4 are the frames
    as loaded."""
    rng = np.random.default_rng(11)
    scene = np.stack([texture((200, 200), rng, sigma=3.0)] * 4)          # same structure in every plane, like a scene
    n, f, a_low = 10, 0.3, 1e-4           # quiet enough for phase correlation to find 0.3 px
    frames = []
    for k in range(n):
        s = 0.0 if k == 0 else f
        shifted = np.stack([bu.undo_shift(p.astype(np.float32), -s, -s) for p in scene])   # content at +s
        frames.append(lrn.poisson_gaussian(shifted, a_low, 0.0, rng).astype(np.float32))
    # The known shifts, as aligned_frames would report them (its estimator is tested elsewhere).
    raw = np.stack(frames)
    shifts = np.array([[0.0, 0.0]] + [[f, f]] * (n - 1))
    stack = np.stack([raw[0]] + [np.stack([bu.undo_shift(p, f, f) for p in fr]) for fr in raw[1:]])
    e = 4
    stack, raw = stack[:, :, e:-e, e:-e], raw[:, :, e:-e, e:-e]
    old = lrn.burst_pairs(stack)
    new = lrn.burst_pairs(stack, raw=raw, shifts=shifts)
    factor = ((1 - f) ** 2 + f ** 2) ** 2                                              # 0.336
    assert old["model"]["a"] == pytest.approx(a_low * factor, rel=0.2)
    assert new["model"]["a"] == pytest.approx(a_low, rel=0.08)
    assert new["shift_truth"] and not old["shift_truth"] and new["model_frame"] == 0
    assert [p["frame"] for p in new["pairs"]] == [1, 2, 3, 4]
    np.testing.assert_allclose(new["pairs"][0]["noisy"] * new["pairs"][0]["gain"][:, None, None],
                               raw[1], rtol=1e-5)                                          # frame as loaded
    with pytest.raises(ValueError):
        lrn.burst_pairs(stack, raw=raw)


def test_aligned_frames_keep_raw_returns_the_frames_as_loaded():
    _, stack = synthetic_stack(n=3)
    aligned, shifts, raw = bu.aligned_frames(list(stack), keep_raw=True)
    np.testing.assert_array_equal(raw, stack)
    np.testing.assert_array_equal(aligned[0], stack[0])
    assert shifts.shape == (3, 2)


# ---------------------------------------------------------------------------
# Noise2Noise (ambition item)
# ---------------------------------------------------------------------------

def burst_with_drift(n=10, seed=12):
    """A static scene, n Poisson-Gaussian frames, frame 7 two percent brighter (outdoor light drift)."""
    rng = np.random.default_rng(seed)
    scene = np.stack([texture((80, 96), rng) for _ in range(4)])
    frames = np.stack([lrn.poisson_gaussian(scene, A, B, rng) for _ in range(n)]).astype(np.float32)
    frames[7] *= 1.02
    return scene, frames


def test_n2n_pairs_use_unscored_consecutive_frames_with_independent_noise():
    """Frames 0-4 never appear; pairs are consecutive; the target's noise is independent of the
    input's (correlation ~ 0) and its brightness matches the input's after the drift is divided out."""
    scene, frames = burst_with_drift()
    shifts = np.zeros((len(frames), 2))
    pairs = lrn.n2n_pairs(frames, frames, shifts, A, B)
    assert len(pairs) == 4                                    # (5,6) (6,7) (7,8) (8,9)
    clean = lrn.stabilize(scene[:, 1:-1, 1:-1], A, B)[0]
    for x, t in pairs:
        assert x.shape == t.shape == clean.shape
        assert abs(np.corrcoef((x - clean).ravel(), (t - clean).ravel())[0, 1]) < 0.03
        assert abs(np.mean(t - x)) < 0.002                     # 2% drift (~0.03 here) divided out
    inp7 = pairs[2][0]                                         # frame 7 is the INPUT of pair (7, 8): kept as is
    assert np.mean(inp7 - clean) > 0.005       # 2% brighter ~ 1% after the square-root transform (se ~ 0.0003)


def test_pair_gains_are_unbiased_where_least_squares_is_not():
    """Two noisy frames of one scene, the second 2% brighter: the ratio of sums recovers 1.02; the
    least-squares fit against a noisy reference (noise_iso.frame_gains) reads low by about
    var / c^2 (regression dilution), which is why n2n_pairs does not use it."""
    rng = np.random.default_rng(17)
    scene = np.full((4, 300, 300), 0.1)
    a = 4e-3                                                  # strong noise makes the dilution visible
    x, t = (lrn.poisson_gaussian(scene, a, 0.0, rng) * g for g in (1.0, 1.02))
    np.testing.assert_allclose(lrn.pair_gains(t, x), 1.02, atol=0.003)
    dilution = 1 / (1 + a * 0.1 / 0.1 ** 2)                   # c^2 / (c^2 + var), var = a c
    np.testing.assert_allclose(lrn.nx.frame_gains(t, x), 1.02 * dilution, atol=0.006)


def test_pair_sampler_cuts_the_same_place_from_input_and_target():
    inp = np.random.default_rng(13).random((4, 40, 50)).astype(np.float32)
    target, noisy = lrn.make_pair_sampler([(inp, inp + 1.0)])(np.random.default_rng(14), 8, 16)
    assert target.shape == noisy.shape == (8, 4, 16, 16)
    np.testing.assert_allclose(target - noisy, 1.0, atol=1e-6)


def test_noise2noise_approaches_supervised_training():
    """Known result (Lehtinen et al. 2018): with zero-mean, independent target noise, training on noisy
    targets reaches about the same denoiser as training on clean ones. Same textures, same noise, same
    steps: N2N's error must be well below the input's and within 1.6x the supervised error."""
    rng = np.random.default_rng(15)
    scenes = [np.stack([texture((96, 96), rng, 3.0) for _ in range(4)]) for _ in range(2)]
    clean = [lrn.stabilize(s, A, B)[0] for s in scenes]
    noisy = lambda s: lrn.stabilize(lrn.poisson_gaussian(s, A, B, rng), A, B)[0]
    n2n = [(noisy(s), noisy(s)) for s in scenes for _ in range(6)]           # noisy input, noisy target
    sup = [(noisy(s), c) for s, c in zip(scenes, clean) for _ in range(6)]   # noisy input, clean target
    net_n2n, _ = lrn.train(None, None, steps=300, batch=16, patch=32, sampler=lrn.make_pair_sampler(n2n))
    net_sup, _ = lrn.train(None, None, steps=300, batch=16, patch=32, sampler=lrn.make_pair_sampler(sup))
    truth = np.stack([texture((64, 64), rng, 3.0) for _ in range(4)])
    y = lrn.poisson_gaussian(truth, A, B, rng).astype(np.float32)
    err = lambda net: float(np.mean((lrn.learned_denoise_planes(y, A, B, net=net) - truth) ** 2))
    e_in = float(np.mean((y - truth) ** 2))
    assert err(net_n2n) < 0.7 * e_in and err(net_n2n) < 1.6 * err(net_sup)


def test_n2n_training_windows_avoid_the_test_crop():
    test = ((project2.FULL_PLANE_SHAPE[1] - project2.PARTB_CROP) // 2,
            (project2.FULL_PLANE_SHAPE[1] + project2.PARTB_CROP) // 2)
    for c in project2.N2N_COLS:
        assert c >= 0 and c + project2.N2N_WINDOW <= project2.FULL_PLANE_SHAPE[1]
        assert c + project2.N2N_WINDOW <= test[0] or c >= test[1]


def test_part_b_with_noise2noise_end_to_end(tmp_path, monkeypatch):
    """--n2n on a 10-frame synthetic sample: frames 5-9 give 4 training pairs; N2N is scored with the
    others, compared with the supervised DnCNN, and its model is never written to the committed path."""
    monkeypatch.setattr(project2.cal, "CAL_DIR", tmp_path / "no_calibration")
    monkeypatch.setattr(lrn, "LearnedPerceptualImagePatchSimilarity", FakeLPIPS)
    rng = np.random.default_rng(16)
    scene = np.stack([texture((128, 128), rng, 2.0) for _ in range(4)])
    black, span = 527.45, 4095 - 527.45
    frames = [bu.planes_to_mosaic(np.clip(black + lrn.poisson_gaussian(scene, A, B, rng) * span, 0, 4095))
              .round().astype(np.uint16) for _ in range(10)]
    burst = tmp_path / "burst.npy"
    sd.save_burst_sample(np.stack(frames), {"cfa_pattern": "RGGB", "files": [f"F{k}" for k in range(10)],
                                            "lens_model": "synthetic", "iso": 2000, "source_dir": "synthetic",
                                            "origin_plane_row_col": [0, 0], "camera_cfa_pattern": "RGGB",
                                            "full_frame_shape": [256, 256]}, burst)
    clean = np.stack([texture((200, 200), rng, 2.0) for _ in range(4)])
    monkeypatch.setattr(project2.lrn, "clean_planes_from_raw", lambda *a, **k: (clean, 64))
    out, n2n_model = tmp_path / "out", tmp_path / "models" / "n2n.pt"
    assert project2.main(["--part-b", "--n2n", "--sample-burst", str(burst), "--output", str(out),
                          "--expected-lens", "any", "--train-steps", "30", "--model", str(tmp_path / "m.pt"),
                          "--n2n-model", str(n2n_model)]) == 0
    summary = pd.read_csv(out / "partB" / "partB_summary.csv")
    assert {"N2N", "N2N - DnCNN"} <= set(summary.method)
    for name in ("partB_dncnn_n2n.pt", "partB_n2n_training_loss.png", "partB_n2n_training_loss.csv"):
        assert (out / "partB" / name).exists(), name
    assert not n2n_model.exists()
    _, meta = lrn.load_model(out / "partB" / "partB_dncnn_n2n.pt")
    assert meta["n_frame_pairs"] == 4 and meta["disjoint_from_test"] is False


def test_n2n_target_bias_in_the_stabilized_domain_is_minus_rho_a_over_4():
    """Review R15. Mean of f(noisy target) mapped back by the algebraic inverse sits -rho a / 4 below
    the clean value, at every signal level (not shrinking with counts), for a full-variance target
    (rho = 1, Poisson-Gaussian) and a smoothed one (rho = 0.6, Gaussian of that variance)."""
    rng = np.random.default_rng(21)
    a, b, n = 6.4e-4, 1.0e-6, 2_000_000
    for x in (0.02, 0.1, 0.5):
        t = rng.poisson(x / a, n) * a + rng.normal(0, np.sqrt(b), n)
        got = isp.vst_inverse(isp.vst_forward(t, a, b).mean(), a, b) - x
        assert got == pytest.approx(lrn.n2n_target_bias(a), rel=0.15), x
        t = x + rng.normal(0, np.sqrt(0.6 * (a * x + b)), n)
        got = isp.vst_inverse(isp.vst_forward(t, a, b).mean(), a, b) - x
        assert got == pytest.approx(lrn.n2n_target_bias(a, 0.6), rel=0.15), x


def test_fourier_truth_is_not_blurred_so_it_does_not_favor_smooth_outputs():
    """Review R17. Frames of a band-limited textured scene really shifted by 0.3 px: against the
    bilinear truth, a slightly blurred copy of the clean scene scores better than the clean scene
    itself; against the Fourier truth the clean scene wins, as it should. Noise model with the
    Fourier stack: a recovered, no resampling correction needed (truth_frames = n)."""
    rng = np.random.default_rng(12)
    h = w = 160
    spec = np.zeros((h, w), complex)
    k = rng.normal(size=(h, w)) + 1j * rng.normal(size=(h, w))
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    spec = k * (np.hypot(fy, fx) < 0.42)
    tex = np.fft.ifft2(spec).real
    tex = 0.4 + 0.07 * tex / tex.std()                 # stays positive (min ~0.07)
    scene = np.stack([tex] * 4)
    n, f, a_low = 10, 0.3, 1e-5
    frames = [lrn.poisson_gaussian(scene if k == 0 else np.stack([bu.fourier_shift_image(p, f, f) for p in scene]),
                                   a_low, 0.0, rng).astype(np.float32) for k in range(n)]
    raw, shifts = np.stack(frames), np.array([[0.0, 0.0]] + [[f, f]] * (n - 1))
    e = (slice(None), slice(None), slice(12, -12), slice(12, -12))
    out = {}
    for name, interp in (("bilinear", cv2.INTER_LINEAR), ("fourier", bu.FOURIER)):
        stack = np.stack([raw[0]] + [np.stack([bu.undo_shift(p, f, f, interp) for p in fr]) for fr in raw[1:]])
        bp = lrn.burst_pairs(stack[e], raw=raw[e], shifts=shifts, interpolation=interp)
        truth = bp["pairs"][0]["truth"]                                    # frame 1's grid
        clean = np.stack([bu.fourier_shift_image(p, f, f) for p in scene])[:, 12:-12, 12:-12]
        blurred = np.stack([bu.undo_shift(bu.undo_shift(p.astype(np.float32), f, f), -f, -f) for p in clean])
        c = (slice(None), slice(8, -8), slice(8, -8))
        out[name] = (np.mean((clean - truth)[c] ** 2), np.mean((blurred - truth)[c] ** 2), bp["model"]["a"])
    assert out["bilinear"][1] < out["bilinear"][0]                         # blurred copy wins: biased truth
    assert out["fourier"][0] < out["fourier"][1]                           # clean wins: unbiased truth
    assert out["fourier"][2] == pytest.approx(a_low, rel=0.1)
    assert lrn.truth_frames(shifts, 0, n, bu.FOURIER) == pytest.approx(n)
