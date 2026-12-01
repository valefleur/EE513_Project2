"""isp_figures.py -- figures and image files for Project 2 Part A. Plotting only, no measurement.
Written with help from Claude (Anthropic).
"""
from pathlib import Path
import textwrap
import cv2
import matplotlib.pyplot as plt
import numpy as np

import my_library.burst as bu


def save_display(img, path, quality=92):
    """Write a display-referred RGB image in [0, 1] as 8-bit PNG or JPEG (by suffix)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in (".jpg", ".jpeg") else []
    cv2.imwrite(str(path), bgr, params)


def crop_grid(panels, row, col, size, path, title, ncols=4):
    """Same crop of several images side by side, each titled (e.g. truth, baseline, ablations).

    Parameters
    ----------
    panels : list of (title, image (H, W, 3) in [0, 1]).
    row, col, size : the crop (pixels of the full images).
    """
    n = len(panels)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.7 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, img) in zip(axes.ravel(), panels):
        ax.imshow(np.clip(img[row:row + size, col:col + size], 0, 1), interpolation="nearest")
        ax.set_title("\n".join(textwrap.wrap(name, 34)), fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def shading_figure(maps, path, title):
    """The four relative-illumination maps (R, G1, G2, B) on one color scale, plus R/G and B/G."""
    fig, axes = plt.subplots(1, 6, figsize=(17, 2.9))
    lo, hi = float(maps.min()), 1.0
    for ax, m, name in zip(axes[:4], maps, bu.RGGB_PLANES):
        im = ax.imshow(m, vmin=lo, vmax=hi, cmap="viridis")
        ax.set_title(f"{name}: corner/center {m[0, 0]:.2f}", fontsize=9)
        ax.axis("off")
    fig.colorbar(im, ax=axes[3], fraction=0.046)
    g = (maps[1] + maps[2]) / 2
    for ax, m, name in ((axes[4], maps[0] / g, "R / G"), (axes[5], maps[3] / g, "B / G")):
        im = ax.imshow(m, cmap="coolwarm", vmin=0.85, vmax=1.15)
        ax.set_title(f"{name} (color shading)", fontsize=9)
        ax.axis("off")
    fig.colorbar(im, ax=axes[5], fraction=0.046)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def noise_model_figure(table, fit, path, title):
    """Variance vs. signal per bin with the fitted var = a x + b line (linear units)."""
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(table["signal"], table["variance"], "o", ms=4, label="bins (robust variance)")
    x = np.linspace(0, table["signal"].max() * 1.05, 50)
    ax.plot(x, fit["a"] * x + fit["b"], "-", label=f"fit a = {fit['a']:.3g}, b = {fit['b']:.3g}")
    ax.set_xlabel("signal (fraction of full scale)")
    ax.set_ylabel("noise variance")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
