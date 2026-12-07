"""learned.py -- Project 2 Part B: a small DnCNN trained on synthetic noise from the measured model.

What is learned, and where. The network denoises the four RGGB Bayer planes (R, G1, G2, B) as
one 4-channel image, at the same point of the pipeline and in the same domain as Part A's
non-local means: after the generalized Anscombe transform (isp.vst_forward), where the noise
has unit variance at every brightness and every ISO. Divided by VST_UNIT, the network's input
always carries noise of sd 1/VST_UNIT, so ONE model serves every ISO; what changes with ISO is
only how strong the signal is relative to that fixed noise. Comparing against NLM in the same
domain makes the comparison about the denoiser, not about the plumbing around it.

The network is the HW7 SmallDnCNN (Prof. James McNames' Lecture 11 stack: depth 3 x 3
convolutions with ReLUs, residual output y - n_hat(y)), widened to 4 input/output channels.

Training pairs are synthetic, as the assignment asks: clean images plus Poisson-Gaussian noise
from the measured model, var(x) = a x + b (linear units; a = K / span, b = read noise^2 in
the same units), with a and b fitted per ISO from that ISO's still-life burst
(burst.noise_model_from_burst, frame N-1 against the mean of the others). Clean images: raw
scenes that are NOT the still life (the detector-scene folder's frames at ISO <= 200), black
level and defects removed, binned 2 x 2 within each plane, which cuts their own noise variance
by 4 (training targets must be much cleaner than the inputs are noisy).

Evaluation is on REAL pairs never seen in training (the assignment: "not on more synthetic
data"): frames of each still-life burst, each against the aligned mean of the burst's other frames,
brightness-matched first (noise_iso.frame_gains); by default the frames are scored as loaded
and the mean is moved onto them (burst_pairs, review R1).

Assignment text paraphrased from Prof. James McNames' Project 2 assignment, Part B. Written
with help from Claude (Anthropic).
"""
import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

import my_library.burst as bu
import my_library.calibration as cal
import my_library.denoiser as dn
import my_library.image_metadata as meta
import my_library.isp as isp
import my_library.metrics as mt
import my_library.noise_iso as nx

try:                                     # LPIPS needs torchmetrics (learning group) and pretrained weights
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
except ImportError:                      # pragma: no cover - depends on the environment
    LearnedPerceptualImagePatchSimilarity = None

VST_UNIT = 32.0          # network input = stabilized value / 32, so its noise sd is 1/32
DEPTH, CHANNELS = 6, 32  # the HW7 / assignment-sized DnCNN
PATCH, BATCH = 64, 16    # plane pixels per side (128 x 128 mosaic px), patches per step
STEPS, LR = 3000, 1e-3   # sized to train in minutes on a laptop CPU
TRAIN_ISOS = (200, 1000, 2000)   # noise levels drawn during training (per patch, uniformly)
CLEAN_MAX_ISO = 200      # clean sources: detector-folder raw frames at or below this ISO
CLEAN_BIN = 2            # bin clean sources 2 x 2 within each plane (noise variance / 4)
TEST_FRAMES = 4          # frames 0..3 of each burst are scored; the last frame fits the noise model
# LPIPS's AlexNet (conv 11/4 with padding 2, then two 3/2 max-pools before its third feature
# slice) needs a tile side of at least 31 px; 64 px leaves the deeper layers a few positions.
LPIPS_MIN_SIDE = 31
_LPIPS_FAILED = False    # set after the first failed setup (offline), so later crops don't retry the download
LPIPS_TILE = 64
SEED = 513


# ---------------------------------------------------------------------------
# The stabilized domain the network works in
# ---------------------------------------------------------------------------

def stabilize(planes, a, b, gain=1.0):
    """Linear planes -> network input: vst_forward with the gain-adjusted model, / VST_UNIT.

    Returns (u, a2, b2): u float32 like planes; a2 = g a and b2 = g^2 b, the per-pixel model
    after gains (isp.nlm_denoise_planes explains the gain rule), needed to invert.
    """
    g = np.broadcast_to(np.asarray(gain, np.float32), np.shape(planes))
    a2, b2 = a * g, b * g * g
    return (isp.vst_forward(planes, a2, b2) / VST_UNIT).astype(np.float32), a2, b2


def unstabilize(u, a2, b2):
    """Network output -> linear planes (algebraic inverse, as for NLM)."""
    return isp.vst_inverse(np.asarray(u, np.float64) * VST_UNIT, a2, b2).astype(np.float32)


def learned_denoise_planes(planes, a, b, gain=1.0, net=None, device="cpu"):
    """Denoise (4, h, w) linear planes with a trained 4-channel SmallDnCNN.

    Same signature as isp.nlm_denoise_planes plus the network, so it drops into
    isp.run_pipeline as cal["denoiser"] = functools.partial(learned_denoise_planes, net=net).
    Fully convolutional: any h, w.
    """
    u, a2, b2 = stabilize(planes, a, b, gain)
    net.to(device).eval()
    with torch.no_grad():
        out = net(torch.from_numpy(np.ascontiguousarray(u))[None].to(device))[0].cpu().numpy()
    return unstabilize(out, a2, b2)


# ---------------------------------------------------------------------------
# Clean images and synthetic training pairs
# ---------------------------------------------------------------------------

def bin_planes(planes, k=CLEAN_BIN):
    """Mean over k x k blocks within each plane: (4, h, w) -> (4, h // k, w // k).

    Each plane keeps its own color; noise variance falls by k^2 while the scene loses detail
    finer than k plane pixels (training sees the world at 1/k scale, a stated trade-off).
    """
    c, h, w = planes.shape
    return planes[:, :h // k * k, :w // k * k].reshape(c, h // k, k, w // k, k).mean(axis=(2, 4)).astype(np.float32)


def clean_planes_from_raw(path, calib, saturation, default_black, k=CLEAN_BIN):
    """One raw frame -> clean-ish linear planes for training: black level (nearest-ISO dark
    frames), defect correction, clip to [0, 1], bin k x k.

    Returns (planes, iso).
    """
    planes_dn, _ = bu.load_rggb_planes_dn(path)
    iso = int(meta.raw_metadata(path).iso)
    black4, _ = cal.black_levels(calib, iso, default_black)
    lin = isp.subtract_black(planes_dn, black4, saturation)
    lin = isp.correct_defects(lin, cal.local_defects(calib, (0, 0), lin.shape[1:], iso))
    return bin_planes(np.clip(lin, 0, 1), k), iso


def poisson_gaussian(x, a, b, rng):
    """Noisy samples of linear planes x: a * Poisson(x / a) + N(0, b), capped at 1 (saturation).

    Mean x and variance a x + b, the measured model; the cap is what subtract_black does to
    real data. a and b may be arrays broadcastable to x (one level per patch).
    """
    counts = rng.poisson(np.maximum(x, 0) / a)
    return np.minimum(counts * a + rng.normal(0.0, 1.0, x.shape) * np.sqrt(b), 1.0)


def make_sampler(cleans, levels):
    """A train_denoiser sampler: random clean patches, a random noise level each, stabilized.

    Parameters
    ----------
    cleans : list of (4, h, w) clean linear planes.
    levels : DataFrame with columns iso, a, b (one row per training noise level).

    Returns
    -------
    sampler(rng, batch, patch) -> (target, noisy), float32 (batch, 4, patch, patch), both in the
    network's domain: stabilize(noisy) as input, stabilize(clean) as the target. Images are
    drawn in proportion to their area, so every clean pixel is equally likely.
    """
    areas = np.array([c.shape[1] * c.shape[2] for c in cleans], float)
    p_img = areas / areas.sum()
    a_lv, b_lv = levels["a"].to_numpy(float), np.maximum(levels["b"].to_numpy(float), 0.0)

    def sampler(rng, batch, patch):
        idx = rng.choice(len(cleans), batch, p=p_img)
        x = np.empty((batch, 4, patch, patch), np.float32)
        for n, i in enumerate(idx):
            c = cleans[i]
            r, col = rng.integers(0, c.shape[1] - patch + 1), rng.integers(0, c.shape[2] - patch + 1)
            x[n] = c[:, r:r + patch, col:col + patch]
        lv = rng.integers(0, len(levels), batch)
        a, b = a_lv[lv].reshape(-1, 1, 1, 1), b_lv[lv].reshape(-1, 1, 1, 1)
        y = poisson_gaussian(x, a, b, rng)
        return (isp.vst_forward(x, a, b) / VST_UNIT).astype(np.float32), \
               (isp.vst_forward(y, a, b) / VST_UNIT).astype(np.float32)
    return sampler


def train(cleans, levels, steps=STEPS, batch=BATCH, patch=PATCH, seed=SEED, device="cpu", progress=None,
          sampler=None):
    """Build a fresh 4-channel SmallDnCNN and train it (MSE, Adam; HW7's loop).

    Default: synthetic pairs from clean images and the noise levels (make_sampler). With `sampler`
    (e.g. make_pair_sampler for Noise2Noise), cleans and levels are ignored and that sampler's
    patches are used; everything else, the architecture, steps, batch and optimizer, is the same.

    Returns (net, info): info from denoiser.train_denoiser plus n_pairs = steps x batch.
    """
    net = dn.build_denoiser(DEPTH, CHANNELS, seed, c_io=4)
    sampler = sampler if sampler is not None else make_sampler(cleans, levels)
    info = dn.train_denoiser(net, None, None, steps, batch, patch, np.random.default_rng(seed), lr=LR,
                             device=device, progress=progress, sampler=sampler)
    info["n_pairs"] = steps * batch
    return net, info


# ---------------------------------------------------------------------------
# Noise2Noise: real noisy targets, no clean image (the ambition item)
# ---------------------------------------------------------------------------

def n2n_target_bias(a, rho=1.0):
    """Second-order bias in linear units of a Noise2Noise network trained in the stabilized domain:
    -rho a / 4, with rho the target's noise variance over a raw frame's (n2n_pairs docstring)."""
    return -rho * a / 4.0


def n2n_pairs(stack, raw, shifts, a, b, exclude=range(TEST_FRAMES + 1), interpolation=cv2.INTER_LINEAR):
    """Noise2Noise training pairs from one aligned burst: (frame i, frame i + 1), both noisy.

    Lehtinen et al. (2018), "Noise2Noise: Learning Image Restoration without Clean Data": with an
    MSE loss the network learns E[target | input]; if the target is the same scene with noise of
    zero mean, independent of the input's, that expectation is the clean scene, so no clean image
    is needed. Here, for consecutive frames i, j = i + 1 not in `exclude`:
        input   raw[i], frame i as loaded: never resampled, so its noise is the noise the network
                will meet at test time (the scored frames are unwarped too)
        target  frame j aligned to frame 0 (stack[j]) and moved onto frame i's grid
                (burst.shift_to_frame), then divided by its brightness relative to frame i
                (pair_gains: outdoor light drifts between frames, which would bias the expectation).
                With bilinear interpolation the two resamplings smooth the target's noise
                (variance x rho <= 1, mean still zero) and also blur its scene, so the expected
                target is the blurred scene and the network learns that blur. With
                interpolation=burst.FOURIER (project2.py's default) both steps are all-pass: rho =
                1 and the expected target is the scene itself (review R17).
    Both are stabilized with the burst's model (stabilize), the same domain as the supervised
    network. The stabilizing transform f is concave, so a noisy target's stabilized mean sits
    below f(clean) (Jensen): to second order E[f(t)] = f(x) + f''(x) var(t) / 2. For
    f(x) = (2/a) sqrt(a x + 3a^2/8 + b), f'(x) = (a x + c)^(-1/2) and f''(x) = -(a/2)(a x + c)^(-3/2)
    with c = 3a^2/8 + b; with var(t) = rho (a x + b) ~ rho (a x + c), the network's target is
    offset by -(rho a / 4)(a x + c)^(-1/2) in stabilized units, and after the inverse (divide by
    f') by -rho a / 4 in linear units: the same at every signal level, not shrinking with counts,
    and small because a is small (at most ~1.6e-4 of full scale, 0.6 DN, at ISO 2000). The 3a^2/8
    term plays no part in it. A supervised target is clean and has no such offset (review R15;
    learned.n2n_target_bias). `exclude` keeps the noise-model frame and the scored frames out of training.
    A border of the largest shift is cut off, where the shifted target has no real data.

    Parameters
    ----------
    stack, raw : (N, 4, h, w) aligned and unwarped linear frames (burst.aligned_frames(keep_raw=True)),
        stack aligned with the same `interpolation`.
    shifts : (N, 2) the frames' shifts.
    a, b : the burst's noise model (linear units).
    exclude : frame indices never used.

    Returns
    -------
    list of (input, target) float32 (4, h', w') pairs in the network's domain.
    """
    use = [k for k in range(stack.shape[0]) if k not in set(exclude)]
    e = max(1, int(np.ceil(np.abs(np.asarray(shifts)).max())))
    cut = (slice(None), slice(e, -e), slice(e, -e))
    pairs = []
    for i, j in zip(use[:-1], use[1:]):
        x = raw[i].astype(np.float64)
        t = bu.shift_to_frame(stack[j], *shifts[i], interpolation).astype(np.float64)
        t = t / pair_gains(t, x)[:, None, None]
        pairs.append((stabilize(x[cut], a, b)[0], stabilize(t[cut], a, b)[0]))
    return pairs


def pair_gains(t, x, low=0.05, high=0.9):
    """Brightness of frame t relative to frame x, per plane, when BOTH are noisy: sum(t) / sum(x).

    noise_iso.frame_gains fits t = g x by least squares through 0, which suits a quiet reference
    (a burst mean) but is biased low when x is a single noisy frame: E[sum t x] = g sum c^2 while
    E[sum x^2] = sum c^2 + sum var, so g shrinks by c^2 / (c^2 + var) (regression dilution;
    about 0.5% at ISO 2000). The ratio of sums has no such term to first order. Pixels are chosen
    on (t + x) / 2, symmetric in the two frames, so the selection favors neither.

    Returns array of 4 gains (1.0 for a plane with no pixel in range).
    """
    g = []
    for c in range(t.shape[0]):
        m = ((t[c] + x[c]) / 2 > low) & ((t[c] + x[c]) / 2 < high)
        g.append(float(t[c][m].sum() / x[c][m].sum()) if m.any() else 1.0)
    return np.asarray(g)


def make_pair_sampler(pairs):
    """A train_denoiser sampler over ready-made (input, target) pairs: random pair (in proportion to
    its area), random patch at the same place in both. Returns sampler(rng, batch, patch) ->
    (target, noisy) float32 (batch, 4, patch, patch), the order train_denoiser expects."""
    areas = np.array([p[0].shape[1] * p[0].shape[2] for p in pairs], float)
    p_pair = areas / areas.sum()

    def sampler(rng, batch, patch):
        x = np.empty((batch, 4, patch, patch), np.float32)
        y = np.empty_like(x)
        for n, k in enumerate(rng.choice(len(pairs), batch, p=p_pair)):
            inp, tgt = pairs[k]
            r, c = rng.integers(0, inp.shape[1] - patch + 1), rng.integers(0, inp.shape[2] - patch + 1)
            x[n], y[n] = tgt[:, r:r + patch, c:c + patch], inp[:, r:r + patch, c:c + patch]
        return x, y
    return sampler


def save_model(net, path, meta_info):
    """state_dict + a meta dict (architecture, training levels, sources) in one .pt file."""
    torch.save({"state_dict": net.state_dict(), "meta": meta_info}, path)


def load_model(path):
    """A saved model -> (net, meta). The architecture comes from the meta, so it must match."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    m = blob["meta"]
    net = dn.SmallDnCNN(depth=m["depth"], channels=m["channels"], c_io=m["c_io"])
    net.load_state_dict(blob["state_dict"])
    return net.eval(), m


# ---------------------------------------------------------------------------
# Real test pairs
# ---------------------------------------------------------------------------

def truth_frames(shifts, k, n, interpolation=cv2.INTER_LINEAR):
    """The n that noise_model_from_burst should use for frame k when its truth was resampled.

    noise_model_from_burst assumes the truth (mean of the other n - 1 frames) has noise
    variance s^2 / (n - 1), so var(d) = s^2 n / (n - 1). Each other frame j was moved onto frame
    0's grid and the mean then onto frame k's, so its noise keeps the fraction
    v_j = burst.resampled_noise_factor(shift_j, shift_k), and the truth's variance is
    r s^2 with r = sum_j v_j / (n - 1)^2. Choosing n_eff with n_eff / (n_eff - 1) = 1 + r,
    i.e. n_eff = 1 + 1 / r, makes the fit exact for white noise. With no shifts (or all whole
    pixels) r = 1 / (n - 1) and n_eff = n. At the ~0.05 px of the real bursts it changes K by
    about 1%; at 0.3 px on every frame by 9%. For frame 0 (shift (0, 0)) only the alignment
    of the others counts.
    """
    if shifts is None:
        return n
    r = sum(bu.resampled_noise_factor(shifts[j], shifts[k], interpolation) for j in range(n) if j != k) / (n - 1) ** 2
    return 1.0 + 1.0 / r


def burst_pairs(stack, n_test=TEST_FRAMES, raw=None, shifts=None, floor=None, interpolation=cv2.INTER_LINEAR):
    """Test pairs and a noise model from one aligned burst, keeping the two apart.

    Every scored frame is compared with the mean of all the other frames (leave-one-out),
    after dividing out its brightness relative to that mean (noise_iso.frame_gains: the light
    drifts between frames outdoors, and that drift is not the denoiser's error). The noise
    model comes from a frame that is never scored.

    Which frame is resampled (review R1). Every aligned frame but 0 has been resampled by
    burst.undo_shift; a bilinear shift by a fraction f per axis scales white-noise variance by
    ((1-f_x)^2 + f_x^2)((1-f_y)^2 + f_y^2) (0.85 at 0.04 px per axis, 0.67 at 0.1 px) and
    correlates neighbors. Two modes:

    shift the truth (raw and shifts given; project2.py's default)
        noise model: frame 0, the only frame never resampled, against the mean of the others on
        its own grid; n corrected for the quieter, resampled others (truth_frames).
        scored: frames 1..n_test as loaded, each against the leave-one-out mean moved onto its
        grid (burst.shift_to_frame). With bilinear interpolation this blurs the truth's scene,
        which does NOT lower every method alike: it favors smoother outputs (review R17; on the
        sample, DnCNN - NLM +0.11 dB raw against a bilinear truth, -1.05 dB against an
        all-pass one). With interpolation=burst.FOURIER (project2.py's default) the alignment
        and the move are all-pass: no blur, and the truth's noise is exactly 1/(n - 1) of a
        frame's.
    resample the frames (no raw; --no-shift-truth, the original construction)
        noise model: the last frame, resampled; scored: frames 0..n_test-1, resampled. With
        bilinear interpolation K reads low by the factor above (on the sample burst, 6-38% per
        frame); a Fourier shift leaves the noise as it was.

    Parameters
    ----------
    stack : (N, 4, h, w) aligned linear frames (burst.aligned_frames), N >= n_test + 2.
    n_test : number of frames scored.
    raw, shifts : the unwarped frames (N, 4, h, w) and the (N, 2) shifts from
        aligned_frames(..., keep_raw=True), cropped like stack; both or neither.
    floor : calibration.read_noise_floor dict for this ISO, or None. Given, b is fixed at the
        dark frames' value and only a is fitted (burst.noise_model_from_burst).
    interpolation : cv2 flag or burst.FOURIER; the one `stack` was aligned with.

    Returns
    -------
    dict with model (noise_model_from_burst dict), model_frame, pairs (list of dicts: frame,
    noisy, truth, gain), n (frames in the burst), shift_truth (bool).
    """
    n = stack.shape[0]
    if n < n_test + 2:
        raise ValueError(f"need at least {n_test + 2} frames, got {n}")
    if (raw is None) != (shifts is None):
        raise ValueError("pass raw and shifts together")
    shift_truth = raw is not None
    total = stack.astype(np.float64).sum(0)

    def pair(k):
        t = (total - stack[k]) / (n - 1)
        if shift_truth:
            return raw[k].astype(np.float64), bu.shift_to_frame(t, *shifts[k], interpolation).astype(np.float64)
        return stack[k].astype(np.float64), t

    model_frame, scored = (0, range(1, n_test + 1)) if shift_truth else (n - 1, range(n_test))
    s, t = pair(model_frame)
    g = nx.frame_gains(s, t)
    model = bu.noise_model_from_burst(s / g[:, None, None], t, truth_frames(shifts, model_frame, n, interpolation),
                                      b_fixed=floor["b"] if floor else None, b_sd=floor["b_sd"] if floor else 0.0)
    pairs = []
    for k in scored:
        s, t = pair(k)
        g = nx.frame_gains(s, t)
        pairs.append({"frame": k, "noisy": (s / g[:, None, None]).astype(np.float32),
                      "truth": t.astype(np.float32), "gain": g})
    return {"model": model, "model_frame": model_frame, "pairs": pairs, "n": n, "shift_truth": shift_truth}


def reference_residual_noise(stack, k):
    """Noise left in the leave-one-out mean of frame k, from an even/odd half split of the others.

    Returns (sigma_std, sigma_mad) in linear units (burst.half_split_sigma).
    """
    others = [i for i in range(stack.shape[0]) if i != k]
    even, odd = others[0::2], others[1::2]
    return bu.half_split_sigma(stack[even].mean(0), stack[odd].mean(0), len(even), len(odd))


# ---------------------------------------------------------------------------
# Scores beyond PSNR / SSIM
# ---------------------------------------------------------------------------

def lpips_slices(shape, tiles, margin, min_side=LPIPS_TILE):
    """Tiles for LPIPS: the PSNR/SSIM grid, coarsened until every tile is at least min_side.

    LPIPS's AlexNet cannot see a tile smaller than LPIPS_MIN_SIDE (its pooling leaves nothing),
    and a few dozen pixels say little about perceptual similarity anyway. Rows and columns are
    reduced separately, down to one; if even one tile is smaller than LPIPS_MIN_SIDE, there is
    no valid grid and [] is returned (LPIPS is then not measured).

    Returns
    -------
    list of (row_slice, col_slice), as metrics.tile_slices.
    """
    h, w = shape[0] - 2 * margin, shape[1] - 2 * margin
    rows = max(1, min(tiles[0], h // min_side))
    cols = max(1, min(tiles[1], w // min_side))
    if h // rows < LPIPS_MIN_SIDE or w // cols < LPIPS_MIN_SIDE:
        return []
    return mt.tile_slices(shape, (rows, cols), margin)


def lpips_tiles(img, ref, slices, device="cpu"):
    """LPIPS (Zhang et al. 2018, AlexNet features) of each tile; None if unavailable.

    torchmetrics' implementation with normalize=True (inputs in [0, 1]); its weights download
    on first use. Per tile, so the mean carries a scene-sampling uncertainty like PSNR and SSIM.
    Lower is better (0 = identical). `slices` should come from lpips_slices: tiles below
    LPIPS_MIN_SIDE are refused here rather than inside AlexNet.
    """
    global _LPIPS_FAILED
    if LearnedPerceptualImagePatchSimilarity is None or not slices or _LPIPS_FAILED:
        return None
    small = [sl for sl in slices if min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < LPIPS_MIN_SIDE]
    if small:
        raise ValueError(f"LPIPS needs tiles of at least {LPIPS_MIN_SIDE} px; got {len(small)} smaller "
                         f"(use lpips_slices)")
    try:
        metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)
    except Exception as err:                                  # offline, no weights: say so once, then stop trying
        print(f"    LPIPS unavailable ({type(err).__name__}: {err}); reported as not measured")
        _LPIPS_FAILED = True
        return None
    to_t = lambda im, sl: torch.from_numpy(np.ascontiguousarray(np.clip(im[sl], 0, 1).transpose(2, 0, 1)))[None].float()
    out = []
    with torch.no_grad():
        for sl in slices:
            metric.reset()
            out.append(float(metric(to_t(img, sl).to(device), to_t(ref, sl).to(device))))
    return np.asarray(out)


def highpass(img, sigma=1.5):
    """Detail layer: image minus its Gaussian blur (per channel)."""
    x = np.asarray(img, np.float64)
    return x - gaussian_filter(x, (sigma, sigma, 0) if x.ndim == 3 else sigma)


def detail_verdict(denoised, truth):
    """Did a denoiser invent detail or erase it, judged against the truth?

    Detail = the high-pass layer (highpass: image minus its Gaussian blur). With hd and ht the
    detail of the denoised image and of the truth, and E[.] the mean over pixels:
        energy_ratio = E[hd^2] / E[ht^2]        (> 1: more fine structure than the scene has)
        kept         = corr(hd, ht)              (how much of the true detail is in the output)
        excess       = E[(hd - ht)^2] / E[ht^2]  (detail error relative to the real detail)
    Verdict: "fabricated" if energy_ratio > 1.1 and kept < 0.8 (extra structure that is mostly
    NOT the scene's); "erased" if energy_ratio < 0.8 (real structure missing); otherwise
    "faithful". The truth is the leave-one-out mean, whose own residual noise adds a little
    detail energy (reference_residual_noise says how little).
    """
    hd, ht = highpass(denoised), highpass(truth)    # detail of each image
    e_out, e_truth = float(np.mean(hd ** 2)), float(np.mean(ht ** 2))     # energy of the detail in output and truth
    kept = float(np.corrcoef(hd.ravel(), ht.ravel())[0, 1])
    ratio = e_out / e_truth
    excess = float(np.mean((hd - ht) ** 2)) / e_truth
    verdict = "fabricated" if ratio > 1.1 and kept < 0.8 else "erased" if ratio < 0.8 else "faithful"
    return {"energy_ratio": ratio, "kept": kept, "excess": excess, "verdict": verdict}


def worst_window(err_a, err_b, size):
    """Top-left (row, col) of the size x size window where method A's squared error most
    exceeds method B's (box mean of err_a^2 - err_b^2 over channels)."""
    d = (np.asarray(err_a, np.float64) ** 2 - np.asarray(err_b, np.float64) ** 2)
    d = d.mean(-1) if d.ndim == 3 else d
    ii = np.pad(d, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    box = ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]
    r, c = np.unravel_index(np.argmax(box), box.shape)
    return int(r), int(c)
