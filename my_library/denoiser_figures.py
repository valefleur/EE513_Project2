"""denoiser_figures.py -- plots for training the denoisers."""
import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curve(losses, path, title, references=None, smooth=25, loglog=False, show=False, dashed=()):
    """Plot the training loss against step and save it.

    Attribution: generalizes hw6.py's plot_losses (log-log loss against iteration).

    Parameters
    ----------
    losses : (N,) loss per step, plotted against step 1..N; or a dict name -> (N,) losses to compare
        several runs on one plot (each drawn as a faint raw curve plus a bold moving average).
    dashed : with a dict, the names drawn only as a dashed moving average (e.g. a curve shifted by a
        prediction, to see whether it lands on another run's curve).
    path : output PNG path. title : axes title.
    references : optional list of (level, label) horizontal reference lines, e.g. the measured MSE
        of the noisy input (the loss of doing nothing) and a floor that no network can beat; each is
        drawn dashed/dotted in black and labelled with its value.
    smooth : window (steps) of a moving average drawn over the raw curve; None or 1 for no average.
    loglog : log scale on both axes (default: log scale on the loss only).
    """
    fig, ax = plt.subplots(figsize=(8, 4.8))
    average = lambda arr: np.convolve(arr, np.ones(smooth) / smooth, mode="valid")
    use_avg = lambda arr: bool(smooth and smooth > 1 and len(arr) >= smooth)
    if isinstance(losses, dict):
        for k, (name, arr) in enumerate(losses.items()):
            arr, color = np.asarray(arr, float), f"C{k}"
            steps = np.arange(1, len(arr) + 1)
            if name in dashed and use_avg(arr):
                ax.plot(steps[smooth - 1:], average(arr), lw=2, ls="--", color="k", label=name)
                continue
            ax.plot(steps, arr, lw=0.8, alpha=0.35, color=color)
            if use_avg(arr):
                ax.plot(steps[smooth - 1:], average(arr), lw=2, color=color, label=f"{name} ({smooth}-step average)")
    else:
        losses = np.asarray(losses, float)
        steps = np.arange(1, len(losses) + 1)
        ax.plot(steps, losses, lw=0.8, alpha=0.5, label="loss at each step")
        if use_avg(losses):
            ax.plot(steps[smooth - 1:], average(losses), lw=2, label=f"{smooth}-step moving average")
    for (level, label), style in zip(references or [], ["--", ":", "-."]):
        ax.axhline(level, color="k", ls=style, lw=1, label=f"{label}: {level:.2e}")
    ax.set_yscale("log")
    if loglog:
        ax.set_xscale("log")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss (mean squared error, linear light)")
    ax.set_title(title, fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if show:
        plt.show()
    fig.savefig(path, dpi=110)
    plt.close(fig)
