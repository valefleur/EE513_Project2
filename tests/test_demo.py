"""Tests for `project2.py --demo` and my_library/demo.py: stage callbacks, previews, window
placement scripts, and a headless run on the committed sample scene.
Run with:  uv run pytest tests/test_demo.py -q
"""
from pathlib import Path
import numpy as np
import pytest

import my_library.demo as demo
import my_library.isp as isp
import project2
from test_isp import BLACK, SAT, ideal_cal


def test_run_pipeline_calls_back_around_every_stage_without_changing_the_result():
    rng = np.random.default_rng(0)
    planes = (BLACK + rng.uniform(0.1, 0.6, (4, 24, 32)) * (SAT - BLACK)).astype(np.float32)
    calls = []
    out, _ = isp.run_pipeline(planes, ideal_cal(), before_stage=lambda s: calls.append(("before", s)),
                              after_stage=lambda s, x, sec, e: calls.append(("after", s, x.shape, sec >= 0)))
    plain, _ = isp.run_pipeline(planes, ideal_cal())
    assert [c[1] for c in calls[0::2]] == list(isp.BASELINE) == [c[1] for c in calls[1::2]]
    assert all(c[0] == "before" for c in calls[0::2]) and all(c[3] for c in calls[1::2])
    assert calls[1][2] == (4, 24, 32) and calls[-1][2] == (48, 64, 3)       # planes first, RGB last
    np.testing.assert_array_equal(out, plain)


def test_stage_preview_kinds():
    planes = np.full((4, 10, 20), 0.25, np.float32)
    lin = demo.stage_preview(planes, SAT, "linear")
    assert lin.shape == (10, 20, 3) and lin[0, 0, 0] == pytest.approx(0.25 ** (1 / 2.2), rel=1e-5)
    raw = demo.stage_preview(planes * SAT, SAT, "raw")
    np.testing.assert_allclose(raw, lin, rtol=1e-5)                        # raw DN / saturation, same gamma
    disp = demo.stage_preview(np.full((3000, 4000, 3), 0.5, np.float32), SAT, "display")
    assert disp.shape == (1200, 1600, 3) and disp[0, 0, 0] == pytest.approx(0.5)


def test_parse_window_and_preview_scripts():
    assert demo.parse_window("700,60,760,620") == (700, 60, 760, 620)
    for bad in ("700,60,760", "a,b,c,d", "10,10,0,5"):
        with pytest.raises(ValueError):
            demo.parse_window(bad)
    v = demo.Viewer("none", (700, 60, 760, 620), 0)
    place, close = v.preview_scripts(Path("out/03_shading.jpg"))
    assert "{700, 60, 1460, 680}" in place and 'name contains "03_shading.jpg"' in place
    assert close == 'tell application "Preview" to close (every window whose name contains "03_shading.jpg")'


def test_demo_runs_headless_on_the_sample_scene(tmp_path, capsys):
    if not project2.SAMPLE_SCENE.exists():
        pytest.skip("committed sample scene not present")
    assert project2.main(["--demo", "--demo-viewer", "none", "--demo-seconds", "0", "--output", str(tmp_path)]) == 0
    out = tmp_path / "demo"
    names = sorted(p.name for p in out.glob("*.jpg"))
    assert names[:10] == ["00_raw.jpg"] + [f"{k:02d}_{s}.jpg" for k, s in enumerate(isp.BASELINE, 1)]
    assert f"{project2.SAMPLE_SCENE.stem}_final.jpg" in names and "10_all_stages.jpg" in names
    text = capsys.readouterr().out
    assert "partC_detections_6.png" in text and "partC_detections_5.png" not in text
    # order: finished image, then the side-by-side sheet, then the project's figures
    assert text.index("_final.jpg") < text.index("10_all_stages.jpg") < text.index("apple_denoisers.png") \
        < text.index("part0_crop_busiest.png")
    for name in ("clean", "noisy", "nlm", "denoisers"):
        assert (out / f"apple_{name}.png").exists()
    assert max(len(line) for line in text.splitlines() if "(image:" not in line) <= project2.DEMO_WIDTH
    assert not (tmp_path / "results2.json").exists()


def test_contact_sheet_grid_labels_and_note(tmp_path):
    import cv2
    items = []
    for k in range(10):
        f = tmp_path / f"{k:02d}.jpg"
        cv2.imwrite(str(f), np.full((300, 400, 3), 25 * k, np.uint8))
        items.append((f, f"{k} stage"))
    sheet = cv2.imread(str(demo.contact_sheet(items, tmp_path / "sheet.jpg", note="a note", tile_w=200)))
    tile_h, cell_h = 150, 150 + demo.SHEET_LABEL_H
    assert sheet.shape == (3 * cell_h, 4 * 200, 3)                            # 10 tiles -> 4 x 3
    r, c = divmod(5, 4)                                                       # tile 5's pixels
    centre = sheet[r * cell_h + demo.SHEET_LABEL_H + tile_h // 2, c * 200 + 100]
    assert abs(int(centre[0]) - 125) <= 3


def test_wide_and_full_windows_use_the_screen(tmp_path):
    import cv2
    f = tmp_path / "wide.png"
    cv2.imwrite(str(f), np.zeros((200, 1000, 3), np.uint8))                  # 5:1
    v = demo.Viewer("none", (700, 60, 760, 620), 0)
    assert v.wide_window(f) == v.window and v.full_window() == v.window       # no screen: unchanged
    v._screen = (1500, 950)
    x, y, w, h = v.wide_window(f)
    assert (x, y, w) == (0, 60, 1500) and h == round(1500 * 0.2 / (1 - demo.TITLE_BAND))
    cv2.imwrite(str(f), np.zeros((1000, 1000, 3), np.uint8))                 # too tall: capped at the screen
    assert v.wide_window(f)[3] == 950 - 60
    assert v.full_window() == (0, 60, 1500, 890)
    place, _ = v.preview_scripts(Path("x.png"), (0, 60, 1500, 890))
    assert "{0, 60, 1500, 950}" in place


def test_reddest_region_finds_the_red_object_not_the_orange_one(tmp_path):
    """Gray-green background, an orange disk and a red disk (linear planes): the red disk's center
    is found within a block, the crop window stays inside the frame, the locator is written."""
    h, w = 300, 400
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.empty((h, w, 3), np.float32)
    rgb[:] = (0.20, 0.30, 0.22)
    disk = lambda cy, cx, r: (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
    rgb[disk(80, 300, 40)] = (0.60, 0.35, 0.08)                             # orange
    rgb[disk(200, 120, 45)] = (0.55, 0.08, 0.07)                            # red
    rgb += np.random.default_rng(0).normal(0, 0.02, rgb.shape).astype(np.float32)
    planes = np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 1], rgb[..., 2]])
    (r, c), score = demo.reddest_region(planes, (1.0, 1.0, 1.0))
    assert abs(r - 200) <= 8 and abs(c - 120) <= 8 and score > 3
    assert demo.crop_origin((200, 120), 192, (h, w)) == (104, 24)
    assert demo.crop_origin((290, 390), 192, (h, w)) == (h - 192, w - 192)    # kept inside the frame
    assert demo.locator(planes, (1, 1, 1), (104, 24), 192, tmp_path / "where.jpg").exists()


def test_denoiser_figure_writes_one_image(tmp_path):
    rng = np.random.default_rng(1)
    clean = rng.uniform(0.2, 0.8, (64, 64, 3))
    versions = {"noisy": clean + rng.normal(0, 0.05, clean.shape), "NLM": clean}
    scores = {k: {"psnr": 30.0, "energy_ratio": 1.0} for k in versions}
    import cv2
    f = demo.denoiser_figure(clean, versions, scores, tmp_path / "fig.png", "test")
    img = cv2.imread(str(f))
    assert img is not None and img.shape[1] > img.shape[0]                  # wide: 3 columns, 2 rows


def test_demo_apple_point_parsing_and_plane_conversion():
    import argparse
    assert demo.parse_point("3425,325") == (3425, 325)
    assert demo.parse_point(" x=3425, y=325 ") == (3425, 325)
    assert demo.parse_point("3425 325") == (3425, 325)
    assert demo.parse_point("AUTO") == "auto"
    for bad in ("3425", "a,b", "1,2,3"):
        with pytest.raises(argparse.ArgumentTypeError):
            demo.parse_point(bad)
    assert demo.image_to_plane(3425, 325, "RGGB") == (162, 1712)
    assert demo.image_to_plane(3425, 325, "BGGR") == (162, 1712)        # (325 - 1) // 2, (3425 - 1) // 2
    assert demo.image_to_plane(3424, 324, "BGGR") == (161, 1711)
    args = project2.build_parser().parse_args(["--demo"])
    assert args.demo_apple is None                                         # -> DEMO_APPLE_XY when the burst is here
    assert project2.build_parser().parse_args(["--demo", "--demo-apple", "100,200"]).demo_apple == (100, 200)


def test_demo_close_up_uses_the_full_burst_when_it_is_on_disk(tmp_path, monkeypatch, capsys):
    """With the still-life burst present (faked here: 8 noisy frames of a full-size frame), the
    close-up uses it even without --data full, centers on DEMO_APPLE_XY, writes the locator, and
    an explicit --demo-apple moves the crop."""
    rng = np.random.default_rng(5)
    h, w = project2.FULL_PLANE_SHAPE
    from scipy.ndimage import gaussian_filter
    import my_library.learned as lrn
    scene = np.stack([gaussian_filter(rng.uniform(0.05, 0.6, (h, w)), 2.0) for _ in range(4)]).astype(np.float32)
    frames = [lrn.poisson_gaussian(scene, 6e-4, 1e-6, rng).astype(np.float32) for _ in range(8)]
    burst = tmp_path / "set3_ISO2000"
    burst.mkdir()
    names = [burst / f"F{k}.dng" for k in range(8)]
    seen = {}

    def fake_source(burst_dir, args, crop=None, at=None):
        seen["at"], seen["crop"] = at, crop
        print("all images from the same camera: ('iPhone 16 Pro Max back camera 6.765mm f/1.78', 6.765, 24, "
              "(256, 144))")                          # the real lens check's line: 104 characters
        cut = lambda f: f[:, at[0]:at[0] + crop, at[1]:at[1] + crop]
        return {"name": burst_dir.name, "where": str(burst_dir), "lens": "fake", "isos": [2000],
                "files": [n.name for n in names], "paths": names, "frames": lambda: (cut(f) for f in frames),
                "cache": None, "origin": at, "full_plane_shape": None}
    monkeypatch.setattr(project2.meta, "get_image_paths", lambda d: names)
    monkeypatch.setattr(project2.bu, "load_rggb_planes", lambda p, black, sat: (frames[0], "BGGR"))
    monkeypatch.setattr(project2, "burst_source", fake_source)
    args = project2.build_parser().parse_args(["--demo", "--demo-viewer", "none", "--demo-seconds", "0",
                                               "--output", str(tmp_path / "out"), "--demosaic-burst", str(burst)])
    viewer = demo.Viewer("none", (0, 0, 10, 10), 0)
    out_dir = tmp_path / "out" / "demo"
    out_dir.mkdir(parents=True)
    step = lambda text: project2.demo_say(text, 2, 4)
    project2.demo_denoisers(args, viewer, out_dir, step, {})
    center = demo.image_to_plane(*project2.DEMO_APPLE_XY, "BGGR")
    assert seen["at"] == demo.crop_origin(center, args.demo_crop, (h, w))
    assert (out_dir / "apple_where.jpg").exists() and (out_dir / "apple_denoisers.png").exists()
    text = capsys.readouterr().out
    assert "image x = 3425, y = 325" in text and "all images from the same camera" in text
    assert max(len(line) for line in text.splitlines()) <= project2.DEMO_WIDTH
    args.demo_apple = (1000, 1500)
    project2.demo_denoisers(args, viewer, out_dir, step, {})
    assert seen["at"] == demo.crop_origin(demo.image_to_plane(1000, 1500, "BGGR"), args.demo_crop, (h, w))

