"""Write the small data set that is committed to the repository, and a capture inventory.

    uv run python make_sample_data.py                       # burst crop + one raw/JPEG pair + inventory
    uv run python make_sample_data.py --scene IMG_1234       # pick the detector scene by file stem
    uv run python make_sample_data.py --crop-origin 700 900  # choose the burst window (plane px)

Run once on the machine that holds images/ (which is .gitignored), then commit sample_data/.
Per Prof. James McNames' Project 2 notes ("Data vs. Code in git repos"): one full raw frame
"covers the full-resolution pipeline and the detector stage", "a 512 by 512 crop of your 16
frames as a .npy file" covers the burst work, the one-command reproduction runs on these, and
the whole repository should stay under 100 MB. The inventory (output/project2/
capture_inventory.md) is the table the README's capture description starts from.
Written with help from Claude (Anthropic).
"""
import argparse
import shutil
import sys
from pathlib import Path


import my_library.image_metadata as meta
import my_library.sample_data as sd
import project2 as p2

N_FRAMES = 16             # "your 16 frames"
CROP_SIZE = 512           # mosaic pixels: 16 x 512 x 512 x 2 bytes = 8.4 MB


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--burst", type=Path, default=p2.DEMOSAIC_BURST_DIR, help="burst to crop")
    p.add_argument("--crop-origin", type=int, nargs=2, metavar=("ROW", "COL"), default=None,
                   help="top-left of the crop in plane pixels (default: most detailed unclipped window)")
    p.add_argument("--scenes", type=Path, default=p2.DETECTOR_SCENES_DIR, help="detector scene folder")
    p.add_argument("--scene", default=None, help="file stem of the scene to commit (default: the first raw file)")
    p.add_argument("--out", type=Path, default=p2.SAMPLE_DIR, help=f"default: {p2.SAMPLE_DIR}")
    p.add_argument("--inventory-root", type=Path, default=p2.PROJECT2_IMAGES)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    paths = sorted(meta.get_image_paths(args.burst))[:N_FRAMES]
    if len(paths) < N_FRAMES:
        raise SystemExit(f"{args.burst}: need {N_FRAMES} raw frames, found {len(paths)}")
    p2.check_lens(paths, p2.EXPECTED_LENS)
    stack, info = sd.export_burst_crop(paths, CROP_SIZE, p2.BLACK_LEVEL_DN, p2.SATURATION_DN, args.crop_origin)
    burst_file = args.out / p2.SAMPLE_BURST.name
    sd.save_burst_sample(stack, info, burst_file)
    print(f"burst crop: {burst_file} {stack.shape} {stack.dtype}, {stack.nbytes / 1e6:.1f} MB, "
          f"plane origin {info['origin_plane_row_col']}, DN {stack.min()}..{stack.max()}")

    raws = sorted(meta.get_image_paths(args.scenes))
    if args.scene:
        raws = [p for p in raws if p.stem == args.scene]
    if not raws:
        raise SystemExit(f"{args.scenes}: no raw file{' named ' + args.scene if args.scene else ''}")
    scene = raws[0]
    p2.check_lens([scene], p2.EXPECTED_LENS)
    jpgs = [scene.with_suffix(s) for s in (".JPG", ".jpg", ".jpeg", ".JPEG") if scene.with_suffix(s).exists()]
    for f in [scene] + jpgs[:1]:
        shutil.copy2(f, args.out / f.name)
        print(f"copied {f} ({f.stat().st_size / 1e6:.1f} MB)")
    if not jpgs:
        print(f"WARNING: no JPEG next to {scene.name}; the detector comparison needs one")

    rows = sd.capture_inventory(args.inventory_root)
    table = sd.inventory_markdown(rows)
    inv = p2.DEFAULT_OUTPUT / "capture_inventory.md"
    inv.parent.mkdir(parents=True, exist_ok=True)
    inv.write_text(table + "\n")
    print(f"\n{table}\n\ninventory: {inv} (fill in the last column, then paste into the README)")
    total = sum(f.stat().st_size for f in args.out.iterdir()) / 1e6
    print(f"{args.out}: {total:.1f} MB in total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
