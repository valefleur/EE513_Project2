"""Tests for my_library/denoiser.py. Run with:  uv run pytest tests -q   (needs the 'learning' group)"""
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

import my_library.demosaic as dm
import my_library.denoiser as dn


@pytest.mark.parametrize("c_in,c_out,k", [(1, 4, 3), (1, 48, 3), (48, 48, 3), (32, 1, 3), (3, 16, 5)])
def test_conv_params_formula_matches_pytorch_count(c_in, c_out, k):
    """Analytic: c_out (c_in k^2 + 1), the formula printed in Professor McNames' notebook."""
    assert dn.num_params(nn.Conv2d(c_in, c_out, k)) == dn.conv_params(c_in, c_out, k) == c_out * (c_in * k * k + 1)


def test_assignment_network_has_37_601_parameters():
    """Hand count: 320 + 4 x 9_248 + 289 = 37_601 for six 3x3 layers of 32 channels."""
    net = dn.SmallDnCNN(depth=6, channels=32)
    assert 32 * (1 * 9 + 1) == 320 and 32 * (32 * 9 + 1) == 9_248 and 1 * (32 * 9 + 1) == 289
    assert dn.num_params(net) == dn.dncnn_params(6, 32) == 320 + 4 * 9_248 + 289 == 37_601


@pytest.mark.parametrize("depth,channels", [(2, 8), (3, 16), (6, 32), (10, 48)])
def test_closed_form_total_matches_counted_total_for_other_sizes(depth, channels):
    net = dn.SmallDnCNN(depth, channels)
    assert dn.num_params(net) == dn.dncnn_params(depth, channels)
    assert dn.num_params(net) == sum(t.numel() for t in net.state_dict().values())     # no hidden buffers
    assert sum(isinstance(m, nn.Conv2d) for m in net.body) == depth                     # depth conv layers


def test_forward_keeps_the_image_size_and_returns_input_minus_predicted_noise():
    torch.manual_seed(0)
    net = dn.SmallDnCNN(6, 32)
    y = torch.rand(2, 1, 40, 56)
    out = net(y)
    assert out.shape == y.shape
    assert torch.allclose(out, y - net.body(y))


def test_zero_weights_give_the_identity_because_the_network_predicts_the_noise():
    net = dn.SmallDnCNN(6, 32)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    y = torch.rand(1, 1, 32, 32)
    assert torch.equal(net(y), y)


def test_receptive_field_is_two_depth_plus_one():
    """Analytic: each 3x3 layer extends the reach by 1 pixel per side, so depth 6 sees +-6 pixels (13 x 13).
    A pixel 6 away changes the center output; a pixel 7 away cannot."""
    torch.manual_seed(1)
    net = dn.SmallDnCNN(6, 32)
    with torch.no_grad():                                   # nonzero biases so ReLUs are active
        for m in net.body:
            if isinstance(m, nn.Conv2d):
                m.bias.add_(0.1)
    y = torch.rand(1, 1, 41, 41)
    base = net.body(y)[0, 0, 20, 20]
    for offset, should_change in ((6, True), (7, False)):
        y2 = y.clone()
        y2[0, 0, 20, 20 + offset] += 1.0
        changed = not torch.equal(net.body(y2)[0, 0, 20, 20], base)
        assert changed == should_change


@pytest.mark.parametrize("cuda,mps,expected", [(True, True, "cuda"), (True, False, "cuda"),
                                                (False, True, "mps"), (False, False, "cpu")])
def test_pick_device_follows_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    device, checks = dn.pick_device()
    assert device == expected and checks["cuda"] == cuda and checks["mps"] == mps
    assert checks["torch"] == torch.__version__


def test_mermaid_diagram_describes_the_network_and_its_skip_connection():
    net = dn.SmallDnCNN(6, 32)
    m = dn.mermaid_diagram(net, "t")
    assert m.splitlines()[0] == "flowchart LR" and "%% t" in m
    assert m.count("Conv 3x3, pad 1") == 6 and m.count("+ ReLU") == 5          # no ReLU after the last layer
    assert "1 → 32 maps" in m and "32 → 1 maps" in m and m.count("32 → 32 maps") == 4
    assert "Y --> L1 --> L2 --> L3 --> L4 --> L5 --> L6" in m and "Y -.->" in m  # chain plus skip edge
    params = [int(p.replace(",", "")) for p in __import__("re").findall(r"([\d,]+) params", m)]
    assert sum(params) == dn.num_params(net) == 37_601                         # node labels add up to the total


def test_mermaid_diagram_rejects_unsupported_layers():
    net = dn.SmallDnCNN(3, 8)
    net.body[1] = nn.Tanh()
    with pytest.raises(ValueError):
        dn.mermaid_diagram(net)


# ---- training the ordinary way (problem 7) -----------------------------------------------------
import numpy as np


def _smooth_image(shape=(160, 220), seed=0):
    from scipy.ndimage import gaussian_filter
    img = gaussian_filter(np.random.default_rng(seed).random(shape), 6)
    return ((img - img.min()) / np.ptp(img) * 0.6 + 0.2).astype(np.float64)


def test_sample_patch_pairs_use_the_same_positions_stay_left_of_col_limit_and_are_reproducible():
    clean = np.arange(100 * 200, dtype=np.float64).reshape(100, 200)       # every pixel identifies its position
    noisy = clean + 0.5
    x, y = dn.sample_patch_pairs(noisy, clean, 50, 16, np.random.default_rng(0), col_limit=140)
    assert x.shape == y.shape == (50, 1, 16, 16) and x.dtype == np.float32
    assert np.allclose(y - x, 0.5)                                         # same position in both images
    cols = (x[:, 0, 0, 0] % 200).astype(int)
    assert cols.max() + 16 <= 140 and cols.min() >= 0                      # never reaches the held-out columns
    x2, _ = dn.sample_patch_pairs(noisy, clean, 50, 16, np.random.default_rng(0), col_limit=140)
    assert np.array_equal(x, x2)


def test_training_beats_doing_nothing_and_is_reproducible():
    """A white-noise-corrupted smooth image: the loss of doing nothing is sigma^2; a trained denoiser must go below it."""
    clean = _smooth_image()
    sigma = 0.1
    noisy = clean + sigma * np.random.default_rng(1).standard_normal(clean.shape)
    runs = []
    for _ in range(2):
        net = dn.build_denoiser(3, 16, seed=0)
        runs.append(dn.train_denoiser(net, noisy, clean, steps=150, batch=8, patch=32,
                                      rng=np.random.default_rng(2), col_limit=150, lr=1e-3))
    losses = runs[0]["losses"]
    assert losses.shape == (150,) and runs[0]["lr"] == 1e-3
    baseline = np.mean((noisy[:, :150] - clean[:, :150]) ** 2)                # measured, ~sigma^2
    assert baseline == pytest.approx(sigma ** 2, rel=0.05)
    assert losses[-30:].mean() < 0.7 * baseline < losses[:5].mean() * 1.2     # starts near doing nothing, ends well below
    assert np.array_equal(runs[0]["losses"], runs[1]["losses"])                # same seeds, same run (CPU)


def test_build_denoiser_is_reproducible_and_different_seeds_differ():
    a, b, c = dn.build_denoiser(4, 8, 0), dn.build_denoiser(4, 8, 0), dn.build_denoiser(4, 8, 1)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not all(torch.equal(p, q) for p, q in zip(a.parameters(), c.parameters()))


def test_denoise_image_returns_a_numpy_array_of_the_same_shape_and_the_identity_for_zero_weights():
    net = dn.SmallDnCNN(4, 8)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    img = np.random.default_rng(0).random((37, 53))
    out = dn.denoise_image(net, img)
    assert isinstance(out, np.ndarray) and out.shape == img.shape and out.dtype == np.float32
    assert np.allclose(out, img, atol=1e-7)


def test_spike_ratio_is_one_for_a_flat_curve_and_finds_an_injected_spike():
    flat = np.full(200, 0.01)
    assert dn.spike_ratio(flat) == pytest.approx(1.0)
    spiky = flat.copy()
    spiky[120] = 0.03
    assert dn.spike_ratio(spiky) == pytest.approx(3.0)


def test_plot_loss_curve_writes_png_and_hw6_wrapper_target_exists(tmp_path):
    import my_library.denoiser_figures as dnf
    p = tmp_path / "loss.png"
    dnf.plot_loss_curve(np.linspace(1, 0.1, 100) + 0.01, str(p), "t", references=[(0.2, "doing nothing"), (0.05, "floor")], smooth=10)
    assert p.stat().st_size > 1_000
    dnf.plot_loss_curve(np.linspace(1, 0.1, 100), str(tmp_path / "l2.png"), "t", smooth=None, loglog=True)
    assert (tmp_path / "l2.png").stat().st_size > 1_000


def test_the_last_allowed_patch_ends_at_the_last_training_column_not_earlier_and_not_later():
    """col_limit = 140, size = 16: the last allowed START is 124, so the patch covers 124..139. Starts beyond 124
    would leak into the held-out columns; a stricter rule (e.g. 0.7 of w - size) would waste training columns."""
    clean = np.tile(np.arange(200, dtype=np.float64), (60, 1))                # pixel value = its column number
    x, _ = dn.sample_patch_pairs(clean, clean, 5_000, 16, np.random.default_rng(0), col_limit=140)
    starts = x[:, 0, 0, 0]
    assert starts.max() == 140 - 16 and starts.min() == 0
    assert x[:, 0, 0, -1].max() == 139                                         # last column ever used in a patch


def test_train_denoiser_reports_progress_once_per_step():
    clean = _smooth_image((80, 100))
    seen = []
    dn.train_denoiser(dn.build_denoiser(3, 4, 0), clean + 0.05, clean, steps=7, batch=2, patch=16,
                      rng=np.random.default_rng(0), progress=lambda step, loss: seen.append((step, loss)))
    assert [s for s, _ in seen] == list(range(1, 8)) and all(l > 0 for _, l in seen)


def test_first_step_below_finds_when_the_moving_average_crosses_a_level():
    """Steps 1-40 have loss 8, steps 41-100 have loss 1. The 10-step window ending at step k holds (50 - k) eights
    for k = 41..49, so its mean is (8 (50 - k) + (k - 40)) / 10: 3.1 at k = 47 (not below 3), 2.4 at k = 48."""
    losses = np.concatenate([np.full(40, 8.0), np.full(60, 1.0)])
    assert dn.first_step_below(losses, 3.0, window=10) == 48
    assert dn.first_step_below(losses, 0.5, window=10) is None                # never gets that low


def test_noise2noise_loss_has_a_floor_at_the_target_noise_yet_still_denoises_like_the_clean_target_network():
    """Analytic: with target = clean + n_b, E[(f(y_a) - y_b)^2] = E[(f(y_a) - x)^2] + sigma^2, so the loss cannot fall below
    sigma^2, yet the minimizer is the same function as with the clean target (n_b is independent of the input)."""
    clean = _smooth_image((160, 220))
    sigma = 0.1
    rng = np.random.default_rng(3)
    noisy_a, noisy_b = (clean + sigma * rng.standard_normal(clean.shape) for _ in range(2))
    split = 150
    results = {}
    for name, target in (("clean", clean), ("n2n", noisy_b)):
        net = dn.build_denoiser(3, 16, seed=0)                                  # identical starting weights
        fit = dn.train_denoiser(net, noisy_a, target, steps=400, batch=8, patch=32,
                                rng=np.random.default_rng(4), col_limit=split, lr=2e-3)   # identical patches
        den = dn.denoise_image(net, noisy_a[:, split:])
        results[name] = (fit["losses"][-50:].mean(), np.mean((den - clean[:, split:]) ** 2))
    assert results["n2n"][0] > 0.85 * sigma ** 2                                 # cannot beat the target's own noise
    assert results["clean"][0] < 0.85 * sigma ** 2                               # the clean target has no such floor
    noisy_mse = np.mean((noisy_a[:, split:] - clean[:, split:]) ** 2)
    assert results["n2n"][1] < 0.6 * noisy_mse and results["clean"][1] < 0.6 * noisy_mse     # both denoise held-out pixels
    assert results["n2n"][1] < 2.0 * results["clean"][1]                         # and Noise2Noise is comparable
    assert results["n2n"][0] - results["clean"][0] == pytest.approx(sigma ** 2, rel=0.15)   # the gap IS the noise variance


def test_paired_gap_recovers_a_constant_offset_and_its_standard_error():
    rng = np.random.default_rng(0)
    base = np.linspace(1.0, 0.1, 300)
    a = base + 0.02 + 0.001 * rng.standard_normal(300)                         # run a sits 0.02 above run b
    b = base + 0.001 * rng.standard_normal(300)
    gap, se = dn.paired_gap(a, b, last=100)
    assert gap == pytest.approx(0.02, abs=4 * se) and se == pytest.approx(0.0014 / 10, rel=0.3)   # sd 0.0014 / sqrt(100)
    assert dn.paired_gap(a, a)[0] == 0.0


def test_plot_loss_curve_accepts_several_runs_with_a_dashed_shifted_curve(tmp_path):
    import my_library.denoiser_figures as dnf
    a = np.linspace(1, 0.2, 120) + 0.3
    p = tmp_path / "gap.png"
    dnf.plot_loss_curve({"a": a, "b": a - 0.3, "a shifted": a - 0.3}, str(p), "t",
                        references=[(0.3, "gap")], dashed=("a shifted",), smooth=10)
    assert p.stat().st_size > 1_000


def test_fresh_noise_scores_spread_matches_the_analytic_psnr_sampling_error():
    """A do-nothing network (zero weights: output = input) scores 20 log10(peak / sigma) on average, and its PSNR over
    fresh noise draws of a size x size crop spreads by (10 / ln 10) sqrt(2 / n_pixels): the analytic noise-draw variation."""
    net = dn.SmallDnCNN(3, 4)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    clean = _smooth_image((120, 140))
    sigma, size = 0.05, 48
    scores = dn.fresh_noise_scores(net, clean, (30, 40), size, sigma, 300, np.random.default_rng(0), pad=16)
    assert np.mean(scores) == pytest.approx(20 * np.log10(1.0 / sigma), abs=0.05)
    assert np.std(scores, ddof=1) == pytest.approx(dm.psnr_sampling_error(size * size), rel=0.2)


def test_fresh_noise_scores_are_reproducible_and_vary_between_draws():
    net = dn.build_denoiser(3, 4, 0)
    clean = _smooth_image((120, 140))
    a = dn.fresh_noise_scores(net, clean, (30, 40), 32, 0.05, 4, np.random.default_rng(1))
    b = dn.fresh_noise_scores(net, clean, (30, 40), 32, 0.05, 4, np.random.default_rng(1))
    assert a == b and len(set(a)) == 4
    with pytest.raises(ValueError):
        dn.fresh_noise_scores(net, clean, (5, 40), 32, 0.05, 2, np.random.default_rng(1))     # too close to the edge


def test_score_denoisers_matches_the_analytic_input_psnr_and_the_identity_for_zero_weight_nets():
    nets = {}
    for name in ("a", "b"):
        net = dn.SmallDnCNN(3, 4)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
        nets[name] = net
    clean = _smooth_image((80, 90))
    noisy = clean + 0.05 * np.random.default_rng(0).standard_normal(clean.shape)
    p_in, res = dn.score_denoisers(nets, noisy, clean)
    assert p_in == pytest.approx(20 * np.log10(1 / 0.05), abs=0.1)
    for name, (out, p_out) in res.items():
        assert out.shape == clean.shape and p_out == pytest.approx(p_in, abs=1e-5)       # zero weights: output = input


def test_spike_ratio_handles_runs_shorter_than_its_window():
    """A 20-step quick run is shorter than the default 25-step window; it must still return a sensible number."""
    short = np.full(20, 0.01)
    assert dn.spike_ratio(short) == pytest.approx(1.0)
    short[15] = 0.04
    assert dn.spike_ratio(short) == pytest.approx(4.0, rel=0.05)
    assert np.isnan(dn.spike_ratio([0.1, 0.1]))
