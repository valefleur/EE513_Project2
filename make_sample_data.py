"""Write the small data set that is committed to the repository, and a capture inventory.

    uv run python make_sample_data.py                       # burst crop + one raw/JPEG pair + inventory
    uv run python make_sample_data.py --scene IMG_1234       # pick the detector scene by file stem
    uv run python make_sample_data.py --crop-origin 700 900  # choose the burst window (plane px)
    uv run python make_sample_data.py --tables-only          # only the inventory and the scene table

A "file stem" is a file name without its extension: APC_0689.dng and APC_0689.JPG share the
stem APC_0689, which pairs a raw file with the JPEG from the same shutter press.

Run once on the machine that holds images/ (which is .gitignored), then commit sample_data/.
Per Prof. James McNames' Project 2 notes ("Data vs. Code in git repos"): one full raw frame
"covers the full-resolution pipeline and the detector stage", "a 512 by 512 crop of your 16
frames as a .npy file" covers the burst work, the one-command reproduction runs on these, and
the whole repository should stay under 100 MB.

Tables (pandas, written as CSV):
    output/project2/capture_inventory.csv (+ .md)  one row per capture folder, for the README
    misc/detector_scenes.csv                       one row per detector scene; columns use,
        lighting, objects, hard, notes are filled in by hand and kept on every re-run
Written with help from Claude (Anthropic).
"""
import argparse
import shutil
import sys
from pathlib import Path
import pandas as pd

import my_library.coco as coco
import my_library.image_metadata as meta
import my_library.report as report
import my_library.sample_data as sd
import project2 as p2

N_FRAMES = 16             # "your 16 frames"
CROP_SIZE = 512           # mosaic pixels: 16 x 512 x 512 x 2 bytes = 8.4 MB
SCENE_TABLE = Path("misc/detector_scenes.csv")   # committed; hand-filled columns survive re-runs


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--burst", type=Path, default=p2.DEMOSAIC_BURST_DIR, help="burst to crop")
    p.add_argument("--crop-origin", type=int, nargs=2, metavar=("ROW", "COL"), default=None,
                   help="top-left of the crop in plane pixels (default: most detailed unclipped window)")
    p.add_argument("--scenes", type=Path, default=p2.DETECTOR_SCENES_DIR, help="detector scene folder")
    p.add_argument("--scene", default=None, help="file stem of the scene to commit (default: the first raw file)")
    p.add_argument("--out", type=Path, default=p2.SAMPLE_DIR, help=f"default: {p2.SAMPLE_DIR}")
    p.add_argument("--inventory-root", type=Path, default=p2.PROJECT2_IMAGES)
    p.add_argument("--tables-only", action="store_true",
                   help="write only the capture inventory and the detector-scene table")
    return p


def write_sample(args):
    """The burst crop (.npy + .json) and one detector raw/JPEG pair, into args.out."""
    paths = sorted(meta.get_image_paths(args.burst))[:N_FRAMES]
    if len(paths) < N_FRAMES:
        raise SystemExit(f"{report.rel(args.burst)}: need {N_FRAMES} raw frames, found {len(paths)}")
    p2.check_lens(paths, p2.EXPECTED_LENS)
    stack, info = sd.export_burst_crop(paths, CROP_SIZE, p2.BLACK_LEVEL_DN, p2.SATURATION_DN, args.crop_origin)
    burst_file = args.out / p2.SAMPLE_BURST.name
    sd.save_burst_sample(stack, info, burst_file)
    print(f"burst crop: {report.rel(burst_file)} {stack.shape} {stack.dtype}, {stack.nbytes / 1e6:.1f} MB, "
          f"plane origin {info['origin_plane_row_col']}, DN {stack.min()}..{stack.max()}")

    raws = sorted(meta.get_image_paths(args.scenes))
    if args.scene:
        raws = [p for p in raws if p.stem == args.scene]
    if not raws:
        raise SystemExit(f"{report.rel(args.scenes)}: no raw file{' with stem ' + args.scene if args.scene else ''}")
    scene = raws[0]
    p2.check_lens([scene], p2.EXPECTED_LENS)
    jpg = sd.find_jpeg(scene)
    jpgs = [jpg] if jpg else []
    for f in [scene] + jpgs:
        shutil.copy2(f, args.out / f.name)
        print(f"copied {report.rel(f)} ({f.stat().st_size / 1e6:.1f} MB)")
    if not jpgs:
        print(f"WARNING: no JPEG next to {scene.name}; the detector comparison needs one")
    total = sum(f.stat().st_size for f in args.out.iterdir()) / 1e6
    print(f"{report.rel(args.out)}: {total:.1f} MB in total")


def write_tables(args):
    """Capture inventory (CSV + Markdown) and the merge-safe detector-scene table (CSV)."""
    inv = sd.capture_inventory(args.inventory_root)
    inv_csv = p2.DEFAULT_OUTPUT / "capture_inventory.csv"
    inv_csv.parent.mkdir(parents=True, exist_ok=True)
    inv.to_csv(inv_csv, index=False)
    table = sd.inventory_markdown(inv)
    inv_csv.with_suffix(".md").write_text(table + "\n")
    print(f"\n{table}\n\ninventory: {report.rel(inv_csv)} and .md (fill in the last column, then paste "
          "into the README)")

    existing = pd.read_csv(SCENE_TABLE, dtype=str, keep_default_na=False) if SCENE_TABLE.exists() else None
    scenes = sd.make_scene_table(args.scenes, existing)
    SCENE_TABLE.parent.mkdir(parents=True, exist_ok=True)
    scenes.to_csv(SCENE_TABLE, index=False)
    kept = 0 if existing is None else int((existing[sd.SCENE_HAND_COLUMNS] != "").any(axis=1).sum())
    print(f"scene table: {report.rel(SCENE_TABLE)}, {len(scenes)} scenes, "
          f"{int((scenes['jpeg_file'] == '').sum())} without a JPEG, hand edits kept for {kept}. "
          f"Fill in: {', '.join(sd.SCENE_HAND_COLUMNS)} (lighting: {', '.join(sd.LIGHTING_CHOICES)})")
    problems = coco.check_scene_objects(scenes)
    bad_light = scenes.loc[~scenes["lighting"].isin(("",) + sd.LIGHTING_CHOICES), "stem"].tolist()
    bad_use = scenes.loc[~scenes["use"].isin(("", "y", "n")), "stem"].tolist()
    for stem, msg in problems:
        print(f"  CHECK {stem}: objects: {msg}")
    for stem in bad_light:
        print(f"  CHECK {stem}: lighting must be one of {', '.join(sd.LIGHTING_CHOICES)}")
    for stem in bad_use:
        print(f"  CHECK {stem}: use must be y or n")
    n_use = int((scenes["use"] == "y").sum())
    print(f"  labels: {len(problems) + len(bad_light) + len(bad_use)} problems; {n_use} scenes marked use = y "
          f"(the assignment asks for 10-20)")


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.tables_only:
        write_sample(args)
    write_tables(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
