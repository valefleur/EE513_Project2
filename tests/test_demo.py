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
    assert f"{project2.SAMPLE_SCENE.stem}_final.jpg" in names
    text = capsys.readouterr().out
    assert "partC_detections_6.png" in text and "partC_detections_5.png" not in text
    assert not (tmp_path / "results2.json").exists()
