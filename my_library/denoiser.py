"""denoiser.py -- the small convolutional denoiser from lecture 11 and helpers to size it.

Attribution: SmallDnCNN is Professor James McNames' class from 11_deep_learning_on_ramp_a.ipynb
and 11_deep_learning_on_ramp_b.ipynb (the 'plain stack' of 3 x 3 convolutions and ReLUs that
predicts the noise); num_params is his helper from 11_deep_learning_on_ramp_a.ipynb (it was
previously defined inside hw6.py, which now imports it from here). conv_params and
dncnn_params are the closed-form counts that the notebook prints beside its counted values.
"""
import torch
import torch.nn as nn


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
    """

    def __init__(self, depth=10, channels=48):
        super().__init__()
        layers = [nn.Conv2d(1, channels, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()]
        layers += [nn.Conv2d(channels, 1, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, y):
        """y: (B, 1, H, W) noisy images -> (B, 1, H, W) estimate of the clean images, y - body(y)."""
        return y - self.body(y)                 # residual: subtract the predicted noise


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
