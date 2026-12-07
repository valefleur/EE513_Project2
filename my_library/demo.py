"""demo.py -- the pieces of `project2.py --demo`: preview images of each pipeline stage and a viewer
that shows each image for a few seconds in a window at a fixed place on the screen, then closes it.

Viewers
-------
tk       a matplotlib window (TkAgg backend), placed with Tk's geometry string. Needs tkinter in
         the Python that runs the script (python.org and uv-managed Pythons usually have it;
         Homebrew's needs `brew install python-tk`).
preview  macOS Preview, opened with `open -a Preview` and placed and closed with AppleScript. The
         first time, macOS asks to let the terminal control Preview (System Settings > Privacy &
         Security > Automation). Preview scales the image to the window as it sees fit.
none     prints each image's path and waits; for tests and machines without a screen.
auto     tk if tkinter imports, else preview on macOS, else none.

The window rectangle is (x, y, width, height) in screen points from the top-left corner, the same
for every image, so the terminal can be placed beside it for a screen recording. Two exceptions:
short, wide figures get the full screen width (Viewer.wide_window), and the side-by-side sheet of
every stage gets the whole screen below the window's top edge (Viewer.full_window).

Plotting and display only, no measurement. Written with help from Claude (Anthropic).
"""
from pathlib import Path
import os
import subprocess
import sys
import time
import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.ndimage import gaussian_filter

import my_library.burst as bu

PREVIEW_LONG_SIDE = 1600      # px: previews are shrunk to this, plenty for a window on screen
VIEW_GAMMA = 2.2              # plain gamma for viewing linear data (not the pipeline's tone curve)


def parse_window(text):
    """'x,y,w,h' -> (x, y, w, h) ints, all >= 0 and w, h > 0."""
    try:
        x, y, w, h = (int(v) for v in str(text).split(","))
    except ValueError:
        raise ValueError(f"--demo-window wants x,y,width,height in screen points, got {text!r}") from None
    if min(x, y) < 0 or min(w, h) <= 0:
        raise ValueError(f"--demo-window {text!r}: x, y must be >= 0 and width, height > 0")
    return x, y, w, h


def shrink(img, long_side=PREVIEW_LONG_SIDE):
    """Area-average an (H, W, 3) image down so its long side is at most long_side."""
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def stage_preview(x, saturation, kind):
    """A viewable image of the data at any pipeline stage.

    (4, h, w) planes become the quarter-resolution RGB of burst.planes_to_rgb (nothing
    interpolated). kind "raw": raw DN divided by the saturation level only, so the black
    pedestal still shows; "linear": linear planes or RGB with a plain gamma of 1/2.2 for viewing
    and no exposure, so what changes between previews is the stage; "display": after the tone
    curve, shown as is.

    Parameters
    ----------
    x : (4, h, w) planes or (H, W, 3) RGB.
    saturation : DN, for kind "raw".
    kind : "raw", "linear" or "display".

    Returns
    -------
    (H', W', 3) float32 in [0, 1], at most PREVIEW_LONG_SIDE on its long side.
    """
    a = np.asarray(x, np.float32)
    if a.ndim == 3 and a.shape[0] == 4:
        a = bu.planes_to_rgb(a / saturation if kind == "raw" else a)
    a = np.clip(a, 0, 1)
    if kind in ("raw", "linear"):
        a = a ** (1 / VIEW_GAMMA)
    return shrink(a).astype(np.float32)


def save_rgb(img, path):
    """[0, 1] RGB -> 8-bit JPEG or PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92] if path.suffix.lower() in (".jpg", ".jpeg") else [])
    return path


def tk_available():
    try:
        import tkinter  # noqa: F401
        return True
    except ImportError:
        return False


TITLE_BAND = 0.07            # share of a Tk window's height above the image, for its title
SHEET_COLS = 4               # stage tiles per row in the side-by-side sheet
SHEET_TILE_W = 640           # px per tile; the viewer scales the sheet to the screen
SHEET_LABEL_H = 34           # px of label band above each tile


def contact_sheet(items, path, note="", cols=SHEET_COLS, tile_w=SHEET_TILE_W):
    """Every stage side by side: a grid of labeled thumbnails, written as one image.

    Each item is (image path, label). Tiles are resized to tile_w wide at the first image's aspect
    ratio and laid out left to right, top to bottom, each under a dark band with its label. A
    leftover cell after the last tile holds `note` (lines split on newlines), if any.

    Returns the path written.
    """
    items = list(items)
    first = cv2.imread(str(items[0][0]))
    tile_h = round(tile_w * first.shape[0] / first.shape[1])
    rows = -(-len(items) // cols)
    cell_h = tile_h + SHEET_LABEL_H
    sheet = np.full((rows * cell_h, cols * tile_w, 3), 20, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for k, (f, label) in enumerate(items):
        r, c = divmod(k, cols)
        y0, x0 = r * cell_h, c * tile_w
        img = cv2.resize(cv2.imread(str(f)), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        sheet[y0 + SHEET_LABEL_H:y0 + cell_h, x0:x0 + tile_w] = img
        cv2.putText(sheet, label, (x0 + 10, y0 + 24), font, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    if note and len(items) % cols:
        r, c = divmod(len(items), cols)
        y = r * cell_h + SHEET_LABEL_H + 30
        for line in note.split("\n"):
            cv2.putText(sheet, line, (c * tile_w + 14, y), font, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
            y += 32
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92] if path.suffix.lower() in (".jpg", ".jpeg") else [])
    return path


def image_aspect(path):
    """Height / width of an image file."""
    h, w = cv2.imread(str(path)).shape[:2]
    return h / w


class Viewer:
    """Show an image file for `seconds` at the window rectangle, then close it."""

    def __init__(self, kind="auto", window=(700, 20, 760, 600), seconds=5.0):
        if kind == "auto":
            kind = "tk" if tk_available() else ("preview" if sys.platform == "darwin" else "none")
        if kind == "tk" and not tk_available():
            raise SystemExit("--demo-viewer tk: this Python has no tkinter (try --demo-viewer preview on macOS)")
        if kind == "preview" and sys.platform != "darwin":
            raise SystemExit("--demo-viewer preview needs macOS")
        self.kind, self.window, self.seconds = kind, tuple(window), float(seconds)
        self._screen = None
        if kind == "tk":
            import matplotlib.pyplot as plt
            plt.switch_backend("TkAgg")
            self.plt = plt

    def describe(self):
        x, y, w, h = self.window
        where = f"window at x={x}, y={y}, {w} x {h} points" if self.kind != "none" else "no window"
        return f"viewer: {self.kind} ({where}), {self.seconds:g} s per image"

    def screen(self):
        """(width, height) of the main screen in points, or None without a window (viewer none)."""
        if self._screen is None and self.kind == "tk":
            import tkinter
            root = tkinter.Tk()
            root.withdraw()
            self._screen = (root.winfo_screenwidth(), root.winfo_screenheight())
            root.destroy()
        elif self._screen is None and self.kind == "preview":
            r = subprocess.run(["osascript", "-e", 'tell application "Finder" to get bounds of window of desktop'],
                               capture_output=True, text=True)
            try:
                _, _, w, h = (int(v) for v in r.stdout.strip().split(","))
                self._screen = (w, h)
            except ValueError:
                return None
        return self._screen

    def wide_window(self, path):
        """Full screen width from the window's top edge down, as tall as the image needs (plus its
        title band) and no taller than the screen: for short, wide figures."""
        scr = self.screen()
        if scr is None:
            return self.window
        y = self.window[1]
        h = round(scr[0] * image_aspect(path) / (1 - TITLE_BAND))
        return 0, y, scr[0], max(1, min(h, scr[1] - y))

    def full_window(self):
        """The whole screen below the window's top edge (which keeps clear of the menu bar)."""
        scr = self.screen()
        if scr is None:
            return self.window
        y = self.window[1]
        return 0, y, scr[0], max(1, scr[1] - y)

    def show(self, path, title="", window=None):
        """Show `path` for `seconds` at `window` (default: the viewer's own), then close it."""
        path = Path(path)
        window = tuple(window) if window is not None else self.window
        if self.kind == "tk":
            self._show_tk(path, title, window)
        elif self.kind == "preview":
            self._show_preview(path, window)
        else:
            try:
                shown = Path(os.path.relpath(path))
            except ValueError:                        # another drive (Windows)
                shown = path
            print(f"      (image: {shown if not str(shown).startswith('..') else path.name})")
            time.sleep(self.seconds)

    def _show_tk(self, path, title, window):
        plt = self.plt
        x, y, w, h = window
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        fig = plt.figure(facecolor="black")
        win = fig.canvas.manager.window
        win.wm_geometry(f"{w}x{h}+{x}+{y}")
        win.attributes("-topmost", 1)                      # in front of the terminal while it shows
        ax = fig.add_axes([0, 0, 1, 1 - TITLE_BAND] if title else [0, 0, 1, 1])
        ax.imshow(img, interpolation="nearest" if max(img.shape[:2]) < 800 else "antialiased")   # small crops: crisp pixels
        ax.axis("off")
        if title:
            fig.suptitle(title, color="white", fontsize=12, y=0.985)
        plt.show(block=False)
        plt.pause(self.seconds)
        plt.close(fig)

    def preview_scripts(self, path, window=None):
        """The AppleScript that places the Preview window, and the one that closes it."""
        x, y, w, h = tuple(window) if window is not None else self.window
        name = path.name.replace('"', '\\"')
        place = (f'tell application "Preview"\n'
                 f'  repeat 50 times\n'
                 f'    if (exists (first window whose name contains "{name}")) then exit repeat\n'
                 f'    delay 0.1\n'
                 f'  end repeat\n'
                 f'  set bounds of (first window whose name contains "{name}") to {{{x}, {y}, {x + w}, {y + h}}}\n'
                 f'end tell')
        close = f'tell application "Preview" to close (every window whose name contains "{name}")'
        return place, close

    def _show_preview(self, path, window):
        place, close = self.preview_scripts(path, window)
        subprocess.run(["open", "-a", "Preview", str(path)], check=True)
        subprocess.run(["osascript", "-e", place], check=False, capture_output=True)
        time.sleep(self.seconds)
        subprocess.run(["osascript", "-e", close], check=False, capture_output=True)


# ---------------------------------------------------------------------------
# The denoiser close-up (the apple)
# ---------------------------------------------------------------------------

def reddest_region(planes, wb_gains, block=8, sigma_blocks=3.0):
    """Center (row, col), in plane pixels, of the most saturated red region of a frame.

    For finding the red apple in the still life without a hand-set position. The four linear
    planes become white-balanced RGB (burst.planes_to_rgb x the gains), block-averaged by `block`
    plane pixels to beat the noise, then scored per block by redness R / max(G, B), leaving out
    deep shadows (luminance under a third of the median), where noise makes ratios meaningless; a
    saturated red is itself darker than average in luminance, so the cut must stay low. The score is smoothed
    over `sigma_blocks` blocks so a whole object wins over a single red speck, and the maximum is
    returned. An orange object scores lower than a red one (its G is closer to its R).

    Returns
    -------
    (row, col) in plane pixels, and the redness at that point.
    """
    rgb = bu.planes_to_rgb(np.asarray(planes, np.float32)) * np.asarray(wb_gains, np.float32)
    h, w = (rgb.shape[0] // block) * block, (rgb.shape[1] // block) * block
    b = rgb[:h, :w].reshape(h // block, block, w // block, block, 3).mean(axis=(1, 3))
    lum = b.mean(-1)
    red = b[..., 0] / np.maximum(np.maximum(b[..., 1], b[..., 2]), 1e-4)
    red = np.where(lum > np.median(lum) / 3, red, 0.0)
    s = gaussian_filter(red, sigma_blocks)
    i, j = np.unravel_index(np.argmax(s), s.shape)
    return (int(i * block + block // 2), int(j * block + block // 2)), float(s[i, j])


def parse_point(text):
    """'X,Y' (image pixels; spaces, 'x=' and 'y=' allowed) -> (x, y) ints, or 'auto' as is.

    An argparse type: a bad value gives a message saying what was expected.
    """
    s = str(text).strip().lower()
    if s == "auto":
        return "auto"
    parts = [v.strip().removeprefix("x=").removeprefix("y=").strip() for v in s.replace(" ", ",").split(",") if v.strip()]
    try:
        x, y = (int(round(float(v))) for v in parts)
    except ValueError:
        import argparse
        raise argparse.ArgumentTypeError(f"expected X,Y in image pixels, e.g. 3425,325 (or 'auto'); got {text!r}") from None
    return x, y


def image_to_plane(x, y, pattern):
    """Image pixel (x, y) of the full mosaic -> (row, col) in the RGGB planes.

    The planes start after dm.align_to_rggb drops (dr, dc) rows and columns to put a red site at
    the top left (BGGR: one of each), and each plane pixel covers 2 x 2 image pixels.
    """
    import my_library.demosaic as dm
    dr, dc = dm.rggb_offset(pattern)
    return max(0, (int(y) - dr) // 2), max(0, (int(x) - dc) // 2)


def crop_origin(center, size, shape):
    """Top-left (row, col) of a size x size window centered at `center`, kept inside `shape`."""
    return tuple(int(min(max(c - size // 2, 0), n - size)) for c, n in zip(center, shape))


def locator(planes, wb_gains, origin, size, path, long_side=1200):
    """A gamma-viewed thumbnail of the whole frame with the crop outlined, written to `path`."""
    rgb = np.clip(bu.planes_to_rgb(np.asarray(planes, np.float32)) * np.asarray(wb_gains, np.float32), 0, None)
    rgb = np.clip(rgb / max(float(np.percentile(rgb, 99.5)), 1e-6), 0, 1) ** (1 / VIEW_GAMMA)
    s = long_side / max(rgb.shape[:2])
    img = cv2.resize(rgb, (round(rgb.shape[1] * s), round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(np.round(img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    r0, c0 = origin
    cv2.rectangle(bgr, (round(c0 * s), round(r0 * s)), (round((c0 + size) * s), round((r0 + size) * s)),
                  (0, 255, 255), 3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return path


def denoiser_figure(clean, versions, scores, path, title, diff_gain=4.0):
    """The denoiser comparison: top row the images, bottom row what each one got wrong.

    Top: the clean reference, then each version (noisy, NLM, DnCNN, N2N, ...) as rendered for
    display, titled with its PSNR against the clean image and its detail energy ratio (high-pass
    energy over the clean image's: < 1 smoothed, > 1 added structure). Bottom: under the clean
    image its own fine detail (the high-pass layer, learned.highpass), under each version its
    difference from the clean image, both as gray luminance around mid-gray, multiplied by
    `diff_gain` and on one shared scale, so noise left in, detail removed and anything invented
    all show and compare directly.

    Parameters
    ----------
    clean : (H, W, 3) display image in [0, 1]. versions : dict name -> (H, W, 3) display image.
    scores : dict name -> dict with psnr and energy_ratio. path : output file. title : str.

    Returns the path written. Drawn with an Agg canvas, so no window opens.
    """
    names = list(versions)
    n = len(names) + 1
    fig = Figure(figsize=(3.2 * n, 7.0), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, n)
    lum = lambda img: np.asarray(img, np.float64).mean(-1)
    show_diff = lambda d: np.clip(0.5 + diff_gain * d, 0, 1)
    axes[0, 0].imshow(np.clip(clean, 0, 1), interpolation="nearest")
    axes[0, 0].set_title("clean: aligned burst mean", fontsize=10)
    detail = lum(clean) - gaussian_filter(lum(clean), 1.5)
    axes[1, 0].imshow(show_diff(detail), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1, 0].set_title(f"its fine detail (x{diff_gain:g})", fontsize=10)
    for k, name in enumerate(names, 1):
        img, s = versions[name], scores[name]
        axes[0, k].imshow(np.clip(img, 0, 1), interpolation="nearest")
        axes[0, k].set_title(f"{name}: {s['psnr']:.2f} dB, detail x{s['energy_ratio']:.2f}", fontsize=10)
        axes[1, k].imshow(show_diff(lum(img) - lum(clean)), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[1, k].set_title(f"{name} - clean (x{diff_gain:g})", fontsize=10)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    return path
