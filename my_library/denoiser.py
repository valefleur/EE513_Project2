"""denoiser.py -- the small convolutional denoiser from lecture 11 and helpers to size it.

Attribution: SmallDnCNN is Professor James McNames' class from 11_deep_learning_on_ramp_a.ipynb
and 11_deep_learning_on_ramp_b.ipynb (the 'plain stack' of 3 x 3 convolutions and ReLUs that
predicts the noise); num_params is his helper from 11_deep_learning_on_ramp_a.ipynb (it was
previously defined inside hw6.py, which now imports it from here). conv_params and
dncnn_params are the closed-form counts that the notebook prints beside its counted values.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import my_library.demosaic as dm


def num_params(module):
    """Number of trainable parameters (weights and biases) in a PyTorch module.

    Attribution: Professor James McNames, 11_deep_learning_on_ramp_a.ipynb.

    Parameters
    ----------
    module : torch.nn.Module.

    Returns
    -------
    int : sum of the element counts of every parameter tensor of `module`.
    """
    return sum(t.numel() for t in module.parameters())


def conv_params(c_in, c_out, k=3):
    """Closed-form parameter count of one k x k convolution layer with a bias.

    Math: each of the c_out output maps has one k x k kernel per input map (c_in * k^2
    weights) plus one bias, so
        params = c_out * (c_in * k^2 + 1).
    This is the formula printed in 11_deep_learning_on_ramp_a.ipynb (Professor James McNames).

    Parameters
    ----------
    c_in, c_out : input and output channel counts. k : kernel side (3 for a 3 x 3 kernel).

    Returns
    -------
    int : weights plus biases of the layer.
    """
    return c_out * (c_in * k * k + 1)


def dncnn_params(depth, channels, c_io=1, k=3):
    """Closed-form parameter count of SmallDnCNN(depth, channels) without building it.

    Layer 1 maps c_io -> channels, layers 2..depth-1 map channels -> channels, and the last
    layer maps channels -> c_io (ReLUs have no parameters), so
        params = conv_params(c_io, channels) + (depth - 2) conv_params(channels, channels)
                 + conv_params(channels, c_io).
    """
    return (conv_params(c_io, channels, k) + (depth - 2) * conv_params(channels, channels, k)
            + conv_params(channels, c_io, k))


class SmallDnCNN(nn.Module):
    """Lecture 11's plain stack: `depth` 3 x 3 convolutions with ReLUs between them, predicting the noise.

    Attribution: Professor James McNames, 11_deep_learning_on_ramp_a.ipynb /
    11_deep_learning_on_ramp_b.ipynb. The notebook's defaults are depth=10, channels=48; the
    Project 2 assignment asks for depth=6, channels=32.

    The convolutions use padding=1, so the output has the same height and width as the input.
    The body predicts the NOISE n_hat(y) and forward returns y - n_hat(y) (residual learning):
    the network only has to learn what to remove, and an untrained network starts near the
    identity rather than near a black image.

    Parameters
    ----------
    depth : number of convolution layers (>= 2). channels : width of the hidden layers.
    c_io : input and output channels: 1 for a gray image (HW7), 4 for the R, G1, G2, B Bayer
        planes of Project 2 Part B (one network sees all four colors, as the NLM does).
    """

    def __init__(self, depth=10, channels=48, c_io=1):
        super().__init__()
        layers = [nn.Conv2d(c_io, channels, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()]
        layers += [nn.Conv2d(channels, c_io, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, y):
        """y: (B, c_io, H, W) noisy images -> (B, c_io, H, W) estimate of the clean images, y - body(y)."""
        return y - self.body(y)                 # residual: subtract the predicted noise


def build_denoiser(depth, channels, seed, c_io=1):
    """A freshly initialized SmallDnCNN with reproducible starting weights.

    Seeds PyTorch's generator first, so the same (depth, channels, seed) always starts from the same
    random weights, and different seeds give different fresh starts. Build a new network for every
    training run; never continue from an earlier run's weights.
    """
    torch.manual_seed(seed)
    return SmallDnCNN(depth=depth, channels=channels, c_io=c_io)


def pick_device():
    """Choose where to train and say what was checked: CUDA first, then Apple's MPS, else the CPU.

    Attribution: the selection order is Professor James McNames' DEVICE line in
    11_deep_learning_on_ramp_b.ipynb; returning the checks as well lets a script print them (an
    M1 laptop should report MPS available).

    Returns
    -------
    (device, checks) : device is 'cuda', 'mps' or 'cpu'; checks is a dict with the PyTorch
    version, whether CUDA is available and whether MPS is available.
    """
    cuda = bool(torch.cuda.is_available())
    mps = bool(torch.backends.mps.is_available())
    device = "cuda" if cuda else "mps" if mps else "cpu"
    return device, {"torch": torch.__version__, "cuda": cuda, "mps": mps}


def mermaid_diagram(net, title=None):
    """Mermaid flowchart (as a string) of a SmallDnCNN-style network, for a README or the report.

    Each convolution, with the ReLU that follows it, becomes one node showing the kernel size,
    padding, input -> output maps and parameter count. The input y reaches the subtraction node
    twice: through the convolution stack (which predicts the noise) and along a dotted skip edge,
    because the network returns y - predicted noise. Paste the string between ```mermaid fences
    (GitHub and most Markdown editors render it).

    Parameters
    ----------
    net : a SmallDnCNN (any module with .body, an nn.Sequential of Conv2d and ReLU layers).
    title : optional comment placed at the top (not drawn).

    Returns
    -------
    str : the Mermaid source, starting with 'flowchart LR'.
    """
    layers, nodes, ids, i = list(net.body), [], [], 0
    while i < len(layers):
        m = layers[i]
        if not isinstance(m, nn.Conv2d):
            raise ValueError(f"unsupported layer {type(m).__name__}; expected Conv2d followed by an optional ReLU")
        relu = i + 1 < len(layers) and isinstance(layers[i + 1], nn.ReLU)
        ids.append(f"L{len(ids) + 1}")
        nodes.append(f'    {ids[-1]}["Conv {m.kernel_size[0]}x{m.kernel_size[1]}, pad {m.padding[0]}'
                     f'<br/>{m.in_channels} → {m.out_channels} maps' + ("<br/>+ ReLU" if relu else "")
                     + f'<br/>{num_params(m):,} params"]')
        i += 2 if relu else 1
    lines = ["flowchart LR"] + ([f"    %% {title}"] if title else [])
    lines += ['    Y(["noisy image y<br/>1 map"])', *nodes,
              '    S{{"subtract<br/>y − n̂"}}', '    O(["denoised estimate<br/>1 map, same size as y"])']
    lines.append("    Y --> " + " --> ".join(ids))
    lines += [f'    {ids[-1]} -->|"predicted noise n̂"| S', '    Y -.->|"y (skip)"| S', "    S --> O",
              "    classDef conv fill:#e8f1fb,stroke:#3b6ea5;", f"    class {','.join(ids)} conv;"]
    return "\n".join(lines)


def sample_patch_pairs(noisy, target, n, size, rng, col_limit=None):
    """`n` random size x size patches taken at the SAME random positions of `noisy` and `target`.

    Patches lie entirely in the columns [0, col_limit), so the columns at and beyond col_limit
    (e.g. the right 30% of the frame) are never seen in training and stay available for scoring.
    No flips or rotations are applied (the notebook's random_patches also augments; the Project 2
    assignment asks only for random patches).

    Attribution: patch-sampling idea after random_patches / training_pairs in
    11_deep_learning_on_ramp_b.ipynb (Professor James McNames).

    Parameters
    ----------
    noisy, target : (H, W) arrays of the same shape (target = the clean image, or a second noisy copy).
    n, size : number of patches and their side. rng : numpy Generator. col_limit : int or None (all columns).

    Returns
    -------
    (x, y) : target and noisy patches, float32 arrays of shape (n, 1, size, size).
    """
    h, w = target.shape
    limit = w if col_limit is None else col_limit          # training may use columns 0 .. limit - 1
    rows = rng.integers(0, h - size + 1, n)
    # A patch starting at column c covers c .. c + size - 1, so the last allowed start is limit - size:
    # the patch then ends exactly at column limit - 1 and never touches the held-out columns.
    cols = rng.integers(0, limit - size + 1, n)
    x = np.stack([target[r:r + size, c:c + size] for r, c in zip(rows, cols)])[:, None].astype(np.float32)
    y = np.stack([noisy[r:r + size, c:c + size] for r, c in zip(rows, cols)])[:, None].astype(np.float32)
    return x, y


def train_denoiser(net, noisy, target, steps, batch, patch, rng, col_limit=None, lr=1e-3, device="cpu",
                   progress=None, sampler=None):
    """Train `net`: input a noisy patch, target the patch of `target`, mean squared error, Adam.

    With target = the clean image this is the ordinary way. With target = a SECOND, independently noisy copy
    it is Noise2Noise: the noise in the target is independent of the noise in the input, so on average it
    cannot be predicted and the minimizer of the squared error is still the clean image (the loss just cannot
    fall below the target's own noise variance).

    Each step draws `batch` random patch pairs (sample_patch_pairs), computes
        loss = mean over pixels of (net(y) - x)^2,
    and takes one Adam step. Adam sizes each weight's step from that weight's own recent gradients
    (a running average of the gradient and of its square), so every weight moves by roughly `lr`
    per step however large or small its gradient is. Because SmallDnCNN returns y minus its
    predicted noise, an untrained network starts near the identity, so the first loss is already
    close to the noise power of the input.

    Attribution: loop after the training loops in 11_deep_learning_on_ramp_b.ipynb and
    12_learned_restoration_and_isps_b.ipynb (Professor James McNames): Adam, F.mse_loss,
    zero_grad / backward / step.

    Parameters
    ----------
    net : the model (modified in place; build a fresh one for each training run).
    noisy, target : (H, W) float arrays. steps, batch, patch : number of steps, patches per step, patch side.
    rng : numpy Generator for the patch positions. col_limit : training uses columns < col_limit.
    lr : Adam learning rate. device : 'cpu', 'cuda' or 'mps'.
    progress : optional callback progress(step, loss) called after every step (step counts from 1),
        e.g. report.progress_dots(steps), so a long run shows that it is alive.
    sampler : optional callable sampler(rng, batch, patch) -> (x, y), target and noisy patches as
        float32 (batch, C, patch, patch). Replaces sample_patch_pairs (noisy and target are then
        ignored): Project 2 Part B draws fresh synthetic noise for every batch.

    Returns
    -------
    dict with 'losses' ((steps,) array, one mean squared error per step), 'seconds' (wall time,
    progress output included), 'progress_seconds' (the part spent in `progress`), 'device', 'lr'.
    """
    net.to(device).train()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    losses, start, printing = np.empty(steps), time.time(), 0.0
    for step in range(steps):
        x, y = sampler(rng, batch, patch) if sampler is not None else \
            sample_patch_pairs(noisy, target, batch, patch, rng, col_limit)
        loss = F.mse_loss(net(torch.from_numpy(y).to(device)), torch.from_numpy(x).to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses[step] = loss.item()
        if progress is not None:
            t0 = time.time()                           # the progress dots are timed apart from training
            progress(step + 1, losses[step])
            printing += time.time() - t0
    return {"losses": losses, "seconds": time.time() - start, "progress_seconds": printing,
            "device": str(device), "lr": lr}


def denoise_image(net, image, device="cpu"):
    """Run a trained network on one 2-D image and return the result as a float32 array (no gradients).

    Attribution: after denoise() in 11_deep_learning_on_ramp_b.ipynb (Professor James McNames).
    The network is fully convolutional, so any image size works; the output is not clipped.
    """
    net.to(device).eval()
    with torch.no_grad():
        return net(torch.from_numpy(np.ascontiguousarray(image, np.float32))[None, None].to(device))[0, 0].cpu().numpy()


def spike_ratio(losses, window=25):
    """Largest ratio of a step's loss to the average of the preceding `window` steps.

    Adam keeps its step near the learning rate even as gradients shrink, so now and then a step
    overshoots and the loss spikes. A ratio near 1 means a smooth curve; a ratio of 2 means some
    step's loss was double its recent average.
    """
    losses = np.asarray(losses, float)
    if len(losses) < 4:
        return float("nan")                                                     # too short to say anything
    window = min(window, len(losses) // 2)                                      # a quick run shorter than the window
    prev = np.convolve(losses, np.ones(window) / window, mode="valid")[:-1]    # mean of the window before each step
    return float(np.max(losses[window:] / prev))


def first_step_below(losses, level, window=25):
    """1-based step at which the `window`-step moving average of `losses` first falls below `level`, or None.

    Used to say when training first beat a reference such as doing nothing (a freshly initialized
    network adds its own random error, so its first losses can sit above that reference).
    """
    avg = np.convolve(np.asarray(losses, float), np.ones(window) / window, mode="valid")
    below = np.flatnonzero(avg < level)
    return int(below[0]) + window if below.size else None      # avg[k] ends at step k + window (1-based)


def paired_gap(losses_a, losses_b, last=50):
    """Mean difference losses_a - losses_b over the last `last` steps, with its standard error.

    The two runs must have used the same patch positions (same rng seed), so step k of each run
    scored the SAME patches; the per-step difference then cancels most of the patch-to-patch
    variation that makes single-step losses jumpy, and its spread is much smaller than the spread
    of either loss. Standard error = standard deviation of the paired differences / sqrt(last)
    (steps are treated as independent, which slightly understates it while the curves still drift).

    Returns (mean_gap, standard_error).
    """
    d = (np.asarray(losses_a, float) - np.asarray(losses_b, float))[-last:]
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def fresh_noise_scores(net, clean, corner, size, sigma, n_draws, rng, pad=16, peak=1.0, device="cpu"):
    """PSNR (dB) of `net` on one fixed crop for `n_draws` fresh draws of Gaussian noise.

    For each draw: add new noise of std `sigma` to the crop plus a `pad`-pixel border of context,
    denoise that window, and score only the central size x size crop against `clean`. The context
    border (pad >= the network's receptive-field radius, 6 pixels for six 3 x 3 layers) means the
    scored pixels are not touched by the zero padding at the window edge, just as when a crop of a
    large denoised region is scored. Only the noise changes between draws, so the spread of the
    scores is the variation due to the noise realization alone.

    Parameters
    ----------
    net : trained network.
    clean : (H, W) clean image (the region being scored).
    corner : (row, col) of the crop in `clean`; it must lie at least `pad` pixels inside the edges.
    size : crop side.
    sigma : noise std (linear light).
    n_draws : number of fresh noise draws.
    rng : numpy Generator.
    pad : context border.
    peak : PSNR peak.
    device : torch device.

    Returns a list of n_draws PSNR values.
    """
    r, c = corner
    window = clean[r - pad:r + size + pad, c - pad:c + size + pad]
    if window.shape != (size + 2 * pad, size + 2 * pad):
        raise ValueError("the crop must lie at least `pad` pixels inside the image")
    scores = []
    for _ in range(n_draws):
        den = denoise_image(net, window + rng.normal(0.0, sigma, window.shape), device)
        scores.append(dm.psnr(den[pad:-pad, pad:-pad], window[pad:-pad, pad:-pad], peak))
    return scores


def score_denoisers(nets, noisy, clean, device="cpu", peak=1.0):
    """Run each network on `noisy` and score input and outputs against `clean` (PSNR in dB, no clipping).

    Parameters
    ----------
    nets : dict name -> trained network. noisy, clean : (H, W) arrays of the same shape.
    device : torch device. peak : PSNR peak.

    Returns
    -------
    (psnr_in, results) : the PSNR of `noisy`, and a dict name -> (output image, PSNR of the output).
    """
    results = {}
    for name, net in nets.items():
        out = denoise_image(net, noisy, device)
        results[name] = (out, dm.psnr(out, clean, peak))
    return dm.psnr(noisy, clean, peak), results
