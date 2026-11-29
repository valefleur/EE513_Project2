"""denoiser_figures.py -- plots for training the denoisers."""
import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curve(losses, path, title, baseline=None, baseline_label="no denoising", smooth=25,
                    loglog=False, show=False):
    """Plot the training loss against step and save it.

    Attribution: generalizes hw6.py's plot_losses (log-log loss against iteration).

    Parameters
    ----------
    losses : (N,) loss per step, plotted against step 1..N.
    path : output PNG path. title : axes title.
    baseline : optional horizontal reference (e.g. the measured MSE of the noisy input, the loss of
        doing nothing); baseline_label names it in the legend.
    smooth : window (steps) of a moving average drawn over the raw curve; None or 1 for no average.
    loglog : log scale on both axes (default: log scale on the loss only).
    """
    losses = np.asarray(losses, float)
    steps = np.arange(1, len(losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(steps, losses, lw=0.8, alpha=0.5, label="loss at each step")
    if smooth and smooth > 1 and len(losses) >= smooth:
        avg = np.convolve(losses, np.ones(smooth) / smooth, mode="valid")
        ax.plot(steps[smooth - 1:], avg, lw=2, label=f"{smooth}-step moving average")
    if baseline is not None:
        ax.axhline(baseline, color="k", ls="--", lw=1, label=f"{baseline_label}: {baseline:.2e}")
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
