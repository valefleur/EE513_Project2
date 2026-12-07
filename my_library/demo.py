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
for every image, so the terminal can be placed beside it for a screen recording.

Plotting and display only, no measurement. Written with help from Claude (Anthropic).
"""
from pathlib import Path
import os
import subprocess
import sys
import time
import cv2
import numpy as np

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


class Viewer:
    """Show an image file for `seconds` at the window rectangle, then close it."""

    def __init__(self, kind="auto", window=(700, 60, 760, 620), seconds=5.0):
        if kind == "auto":
            kind = "tk" if tk_available() else ("preview" if sys.platform == "darwin" else "none")
        if kind == "tk" and not tk_available():
            raise SystemExit("--demo-viewer tk: this Python has no tkinter (try --demo-viewer preview on macOS)")
        if kind == "preview" and sys.platform != "darwin":
            raise SystemExit("--demo-viewer preview needs macOS")
        self.kind, self.window, self.seconds = kind, tuple(window), float(seconds)
        if kind == "tk":
            import matplotlib.pyplot as plt
            plt.switch_backend("TkAgg")
            self.plt = plt

    def describe(self):
        x, y, w, h = self.window
        where = f"window at x={x}, y={y}, {w} x {h} points" if self.kind != "none" else "no window"
        return f"viewer: {self.kind} ({where}), {self.seconds:g} s per image"

    def show(self, path, title=""):
        path = Path(path)
        if self.kind == "tk":
            self._show_tk(path, title)
        elif self.kind == "preview":
            self._show_preview(path)
        else:
            try:
                shown = Path(os.path.relpath(path))
            except ValueError:                        # another drive (Windows)
                shown = path
            print(f"      (image: {shown if not str(shown).startswith('..') else path.name})")
            time.sleep(self.seconds)

    def _show_tk(self, path, title):
        plt = self.plt
        x, y, w, h = self.window
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        fig = plt.figure(facecolor="black")
        win = fig.canvas.manager.window
        win.wm_geometry(f"{w}x{h}+{x}+{y}")
        win.attributes("-topmost", 1)                      # in front of the terminal while it shows
        ax = fig.add_axes([0, 0, 1, 0.93] if title else [0, 0, 1, 1])
        ax.imshow(img)
        ax.axis("off")
        if title:
            fig.suptitle(title, color="white", fontsize=12, y=0.985)
        plt.show(block=False)
        plt.pause(self.seconds)
        plt.close(fig)

    def preview_scripts(self, path):
        """The AppleScript that places the Preview window, and the one that closes it."""
        x, y, w, h = self.window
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

    def _show_preview(self, path):
        place, close = self.preview_scripts(path)
        subprocess.run(["open", "-a", "Preview", str(path)], check=True)
        subprocess.run(["osascript", "-e", place], check=False, capture_output=True)
        time.sleep(self.seconds)
        subprocess.run(["osascript", "-e", close], check=False, capture_output=True)
