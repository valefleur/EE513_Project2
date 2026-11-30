"""sample_data.py -- the small data set committed to the repository, and a capture inventory.

Prof. James McNames' Project 2 notes ("Data vs. Code in git repos", EE 513, Fall 2026) ask that
the repository hold only "enough to run on": one full raw frame for the full-resolution pipeline
and the detector, and "a 512 by 512 crop of your 16 frames as a .npy file" for the burst work,
with the one-command reproduction running on these rather than on the full capture set; and
that the README describe the full capture set ("Camera, lens, ISO, shutter, frame counts, and
what you pointed it at"). This module writes and reads that crop and builds the inventory.

The crop is stored as RAW DIGITAL NUMBERS (uint16, nothing subtracted or scaled), so every
stage from black-level subtraction on can still run, and be ablated, on it. Its top-left site
is red, so the crop is RGGB whatever the camera's own pattern. A .json sidecar with the same
name records where it came from.
Written with help from Claude (Anthropic).
"""
import json
from pathlib import Path

import numpy as np
import rawpy

import my_library.burst as bu
import my_library.demosaic as dm
import my_library.image_metadata as meta

JPEG_SUFFIXES = {".jpg", ".jpeg"}


def crop_mosaic_rggb(mosaic_dn, pattern, plane_row, plane_col, size):
    """Cut a size x size RGGB crop out of a raw mosaic, at a position given in plane pixels.

    Plane pixel (i, j) of rggb_planes(align_to_rggb(mosaic)) is the 2 x 2 tile whose red site
    sits at mosaic row dr + 2i, column dc + 2j, with (dr, dc) = dm.rggb_offset(pattern). The
    crop starts there, so its own tile is RGGB and its planes are the same plane pixels
    [i, i + size/2) x [j, j + size/2).

    Parameters
    ----------
    mosaic_dn : 2-D array, raw digital numbers (e.g. raw.raw_image_visible).
    pattern : str, the mosaic's CFA tile, e.g. "BGGR".
    plane_row, plane_col : int, top-left corner in plane pixels.
    size : int, even crop side in mosaic pixels.

    Returns
    -------
    array (size, size), same dtype, a copy. Raises ValueError if it does not fit.
    """
    if size % 2:
        raise ValueError(f"size must be even, got {size}")
    dr, dc = dm.rggb_offset(pattern)
    r0, c0 = dr + 2 * plane_row, dc + 2 * plane_col
    m = np.asarray(mosaic_dn)
    if r0 < 0 or c0 < 0 or r0 + size > m.shape[0] or c0 + size > m.shape[1]:
        raise ValueError(f"a {size}-px crop at mosaic ({r0}, {c0}) does not fit in {m.shape}")
    return m[r0:r0 + size, c0:c0 + size].copy()


def save_burst_sample(stack_dn, info, path):
    """Write a (N, size, size) uint16 RGGB stack to `path` (.npy) and `info` to its .json sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(stack_dn, np.uint16))
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")


def load_burst_sample(path):
    """Read a committed burst crop and its sidecar.

    Returns
    -------
    stack : uint16 array (N, size, size), raw DN, RGGB.
    info : dict from the .json sidecar (cfa_pattern, files, iso, exposure_s, lens_model, ...).
    """
    path = Path(path)
    return np.load(path), json.loads(path.with_suffix(".json").read_text())


def export_burst_crop(paths, size, black_level, saturation, origin=None, margin=16):
    """Crop the same size x size RGGB window out of every frame of a burst.

    Where: `origin` (plane row, plane col) if given; otherwise the window with the most detail
    and no clipped pixel (bu.find_detail_crop) in the mean G1 plane of the frames, kept
    `margin` plane pixels from the edge so later alignment shifts stay inside the frame. The
    mean is unaligned, which is fine for choosing a window on a tripod burst.

    Parameters
    ----------
    paths : list of raw files (the frames to keep, in order).
    size : int, crop side in mosaic pixels (512 per the project notes).
    black_level, saturation : float, DN, used only to choose the window.
    origin : (int, int) or None.
    margin : int, plane pixels.

    Returns
    -------
    stack : uint16 (N, size, size) RGGB crop, raw DN.
    info : dict for the sidecar.
    """
    mosaics, pattern = [], None
    for p in paths:
        with rawpy.imread(str(p)) as raw:
            pattern = pattern or dm.cfa_pattern(raw)
            mosaics.append(raw.raw_image_visible.copy())
    if origin is None:
        g1 = np.mean([bu.mosaic_to_rggb_planes(m, pattern, black_level, saturation)[1] for m in mosaics], axis=0)
        origin = bu.find_detail_crop(g1, size // 2, margin=margin)
    stack = np.stack([crop_mosaic_rggb(m, pattern, origin[0], origin[1], size) for m in mosaics])
    md = meta.raw_metadata(paths[0])
    info = {"source_dir": str(Path(paths[0]).parent), "files": [Path(p).name for p in paths],
            "camera_cfa_pattern": pattern, "cfa_pattern": "RGGB",
            "origin_plane_row_col": [int(origin[0]), int(origin[1])],
            "origin_mosaic_row_col": [int(dm.rggb_offset(pattern)[0] + 2 * origin[0]),
                                      int(dm.rggb_offset(pattern)[1] + 2 * origin[1])],
            "size": int(size), "iso": int(md.iso), "exposure_s": md.exposure_s,
            "lens_model": meta.camera_identity(paths[0])["lens_model"],
            "declared_black_levels": md.black_levels, "white_level": md.white_level,
            "full_frame_shape": list(mosaics[0].shape)}
    return stack, info


def capture_inventory(root):
    """One row per folder under `root` that holds raw or JPEG files: what the README must describe.

    Parameters
    ----------
    root : path-like, e.g. images/iPhone16/Lightroom/Project2.

    Returns
    -------
    list of dicts: folder (relative to root), raw, jpeg (counts), iso (sorted list),
    shutter (shortest and longest, formatted), lens (set of LensModel strings).
    """
    root = Path(root)
    folders = sorted({p.parent for p in root.rglob("*")
                      if p.is_file() and p.suffix.lower() in meta.RAW_SUFFIXES | JPEG_SUFFIXES})
    rows = []
    for d in folders:
        raws = sorted(p for p in d.iterdir() if p.suffix.lower() in meta.RAW_SUFFIXES)
        jpgs = [p for p in d.iterdir() if p.suffix.lower() in JPEG_SUFFIXES]
        mds = [meta.raw_metadata(p) for p in raws]
        times = sorted(m.exposure_s for m in mds if m.exposure_s)
        rows.append({"folder": str(d.relative_to(root)), "raw": len(raws), "jpeg": len(jpgs),
                     "iso": sorted({m.iso for m in mds if m.iso}),
                     "shutter": (meta._format_exposure(times[0]), meta._format_exposure(times[-1])) if times else None,
                     "lens": sorted({str(m.camera).split(" | ")[-1] for m in mds})})
    return rows


def inventory_markdown(rows):
    """The capture_inventory rows as a Markdown table for the README (description column left blank)."""
    out = ["| Folder | Raw | JPEG | ISO | Shutter | Lens | What it shows |",
           "| :--- | ---: | ---: | :--- | :--- | :--- | :--- |"]
    for r in rows:
        iso = ", ".join(map(str, r["iso"])) or "—"
        sh = "—" if r["shutter"] is None else (r["shutter"][0] if r["shutter"][0] == r["shutter"][1]
                                              else f"{r['shutter'][0]} to {r['shutter'][1]}")
        out.append(f"| `{r['folder']}` | {r['raw']} | {r['jpeg']} | {iso} | {sh} | {'; '.join(r['lens'])} | |")
    return "\n".join(out)
