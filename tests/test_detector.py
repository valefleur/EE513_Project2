"""Tests for Part C: my_library/detector.py, the C-channel ONNX helpers, and project2.py --part-c end to end.
Each checks against a known-good implementation (torchvision, PyTorch) or a constructed case with a known
answer. No detector weights are downloaded: the end-to-end test uses a stand-in detector.
Run with:  uv run pytest tests/test_detector.py -q   (needs the 'learning' group)
"""
import json
import types

import cv2
import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

torch = pytest.importorskip("torch")
tv_ops = pytest.importorskip("torchvision.ops")

import my_library.coco as coco
import my_library.denoiser as dn
import my_library.detector as det
import my_library.learned as lrn
import my_library.onnx_export as ox
import project2


def dets(rows):
    """DataFrame of detections from (name, score, x0, y0, x1, y1) tuples."""
    df = pd.DataFrame(rows, columns=["name", "score", "x0", "y0", "x1", "y1"])
    df.insert(0, "label", [coco.NAME_TO_ID[n] for n in df.name])
    return df[det.COLUMNS]


# ---------------------------------------------------------------------------
# Box comparison
# ---------------------------------------------------------------------------

def test_iou_matrix_matches_torchvision_box_iou():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, (30, 2))
    a = np.hstack([xy, xy + rng.uniform(1, 40, (30, 2))])
    xy = rng.uniform(0, 100, (20, 2))
    b = np.hstack([xy, xy + rng.uniform(1, 40, (20, 2))])
    np.testing.assert_allclose(det.iou_matrix(a, b), tv_ops.box_iou(torch.tensor(a), torch.tensor(b)).numpy(), atol=1e-12)


def test_matching_needs_same_class_and_enough_overlap_one_to_one():
    a = dets([("cup", 0.9, 0, 0, 10, 10), ("cup", 0.8, 0, 0, 10, 10), ("dog", 0.7, 50, 50, 60, 60)])
    b = dets([("cup", 0.6, 1, 1, 11, 11), ("cat", 0.9, 50, 50, 60, 60)])
    assert det.match_count(a, b) == 1                  # one cup pairs once; dog vs cat never
    assert det.agreement(a, b) == pytest.approx(2 * 1 / 5)
    shifted = dets([("cup", 0.6, 6, 6, 16, 16)])       # IoU 16 / 184 < 0.5
    assert det.match_count(a, shifted) == 0
    assert np.isnan(det.agreement(dets([]), dets([])))
    assert det.agreement(a, a) == 1.0


def test_greedy_matching_serves_the_highest_score_first():
    """The 0.9 detection overlaps both boxes of b equally (IoU 2/3) and, going first, takes the first;
    the 0.5 detection then finds only the second (IoU 0.43): 1 match. Serving the 0.5 one first would
    have given 2. Greedy-by-score is COCO's rule, not an optimal assignment."""
    a = dets([("cup", 0.5, 0, 0, 10, 10), ("cup", 0.9, 2, 0, 12, 10)])
    b = dets([("cup", 0.8, 0, 0, 10, 10), ("cup", 0.8, 4, 0, 14, 10)])
    assert det.match_count(a, b) == 1
    assert det.match_count(a.iloc[[0]], b) == 1        # alone, the 0.5 one would match


def test_labels_found_and_scene_statistics():
    d = dets([("cup", 0.9, 0, 0, 1, 1), ("car", 0.6, 0, 0, 1, 1)])
    assert det.labels_found(d, "cup;dog") == 0.5
    assert np.isnan(det.labels_found(d, ""))
    m, se = det.scene_mean_se([0.2, 0.4, np.nan, 0.6])
    assert m == pytest.approx(0.4) and se == pytest.approx(0.2 / np.sqrt(3))
    two = pd.DataFrame({"scene": ["a", "a", "a", "b"], "score": [0.9, 0.9, 0.9, 0.5]})
    mean, se, n = det.confidence_mean_se(two)
    assert mean == pytest.approx(0.7) and n == 2        # mean of scene means, not 0.8 over detections
    assert se == pytest.approx(np.std([0.9, 0.5], ddof=1) / np.sqrt(2))   # over scene means
    assert np.isnan(det.confidence_mean_se(two.iloc[:0])[0])
    assert project2.verdict(0.3, 0.1) == "helps" and project2.verdict(-0.3, 0.1) == "hurts"
    assert project2.verdict(0.1, 0.1) == "neutral" and project2.verdict(0.1, np.nan) == "n/a"


# ---------------------------------------------------------------------------
# Frame of reference
# ---------------------------------------------------------------------------

def scene(h=120, w=160, seed=1):
    t = gaussian_filter(np.random.default_rng(seed).random((h, w, 3)), (4, 4, 0))
    return ((t - t.min()) / (t.max() - t.min())).astype(np.float32)


def phone_view(raw, k, zoom, center=(0.5, 0.5), aspect=16 / 9):
    """What a phone JPEG of `raw` would show: turned k times, a centered (or shifted) crop of the
    given aspect that is 1/zoom of the turned width, a different tone curve, and a different size."""
    rot = np.rot90(raw, k)
    h, w = rot.shape[:2]
    cw = round(w / zoom)
    ch = min(round(cw / aspect), h)
    y0 = round((h - ch) * center[0])
    x0 = round((w - cw) * center[1])
    return cv2.resize(np.ascontiguousarray(rot[y0:y0 + ch, x0:x0 + cw]) ** 0.45, None, fx=0.9, fy=0.9,
                      interpolation=cv2.INTER_AREA), (y0, x0, ch, cw)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("zoom", [1.0, 1.6])
def test_find_alignment_recovers_turn_crop_and_zoom(k, zoom):
    """The regression: the phone JPEG is a 16:9 crop of the 4:3 frame (the real data), turned for a
    portrait shot, optionally zoomed. The alignment must find the turn and the zoom, and the cropped
    version must line up with the JPEG pixel for pixel (correlation of the aligned images > 0.98)."""
    raw = scene(240, 320)
    jpeg, _ = phone_view(raw, k, zoom, aspect=16 / 9 if k % 2 == 0 else 9 / 16)
    a = det.find_alignment(raw, jpeg)
    assert a["k"] == k and a["width_ratio"] == pytest.approx(zoom, rel=0.03) and a["corr"] > 0.95
    aligned = det.to_reference_frame(raw, a, jpeg.shape[:2])
    assert aligned.shape == jpeg.shape
    corr = np.corrcoef(aligned.mean(-1).ravel() ** 0.45, jpeg.mean(-1).ravel())[0, 1]
    assert corr > 0.98


def test_find_alignment_never_stretches_the_image():
    """The old matcher resized a 4:3 image into 16:9; the crop keeps every object's aspect ratio:
    a square in my image is still a square in the aligned version."""
    raw = np.full((240, 320, 3), 0.2, np.float32)
    raw[100:140, 140:180] = 0.9                                  # a 40 x 40 square, centered
    raw += 0.05 * scene(240, 320)                                # texture to match on
    jpeg, _ = phone_view(raw, 0, 1.0)
    aligned = det.to_reference_frame(raw, det.find_alignment(raw, jpeg), jpeg.shape[:2])
    rows, cols = np.nonzero(aligned.mean(-1) > 0.6)
    assert np.ptp(rows) == pytest.approx(np.ptp(cols), abs=2)


def test_find_alignment_finds_an_off_center_crop_to_the_pixel():
    raw = scene(300, 400, seed=4)
    jpeg = np.ascontiguousarray(raw[37:37 + 180, 21:21 + 320]) ** 0.5             # no resize: offsets exact
    a = det.find_alignment(raw, jpeg)
    assert (a["k"], a["x0"], a["y0"]) == (0, 21, 37) and a["width_ratio"] == pytest.approx(400 / 320, rel=0.03)
    assert a["scale"] == pytest.approx(1.0, abs=0.03)                  # same pixel scale: no zoom


def test_to_reference_frame_refuses_a_crop_that_does_not_fit():
    with pytest.raises(ValueError):
        det.to_reference_frame(np.zeros((100, 100, 3)), {"k": 0, "width_ratio": 1.0, "x0": 50, "y0": 0}, (60, 80))


def test_shrink_never_enlarges():
    assert det.shrink(np.zeros((3000, 4000, 3)), 1344).shape == (1008, 1344, 3)
    assert det.shrink(np.zeros((100, 80, 3)), 1344).shape == (100, 80, 3)


def test_read_jpeg_gives_rgb_in_unit_range(tmp_path):
    img = np.zeros((10, 12, 3), np.uint8)
    img[..., 0] = 255                                    # red, written as RGB through cv2's BGR
    cv2.imwrite(str(tmp_path / "x.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out = det.read_jpeg(tmp_path / "x.jpg")
    assert out.dtype == np.float32 and out[..., 0].mean() > 0.95 and out[..., 2].mean() < 0.05


# ---------------------------------------------------------------------------
# The detector wrapper (without weights)
# ---------------------------------------------------------------------------

def test_detector_classes_are_the_coco_list_without_downloading():
    """The weights' metadata ships with torchvision; no download needed."""
    assert list(det.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]) == coco.CATEGORIES


def test_detect_applies_the_threshold_and_names_classes():
    class Model:
        def __call__(self, images):
            assert images[0].shape == (3, 20, 30) and float(images[0].max()) <= 1.0
            return [{"boxes": torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]]),
                     "labels": torch.tensor([47, 18]), "scores": torch.tensor([0.9, 0.3])}]
    d = det.detect(Model(), np.full((20, 30, 3), 2.0), threshold=0.5)
    assert list(d.name) == ["cup"] and d.score.iloc[0] == pytest.approx(0.9) and d.x1.iloc[0] == 3.0


# ---------------------------------------------------------------------------
# ONNX with four channels (HW7's helpers generalized) and GPU timing
# ---------------------------------------------------------------------------

def test_four_channel_onnx_matches_pytorch_and_keeps_its_shape(tmp_path):
    pytest.importorskip("onnxruntime")
    net = dn.build_denoiser(lrn.DEPTH, lrn.CHANNELS, 0, c_io=4)
    info = ox.export_denoiser(net, str(tmp_path / "m.onnx"))
    assert info["input"][1][:2] == [1, 4] and info["external_files"] == []
    session = ox.load_session(str(tmp_path / "m.onnx"))
    x = np.random.default_rng(2).random((4, 37, 53)).astype(np.float32)        # odd size: free H, W
    assert ox.run_onnx(session, x).shape == (4, 37, 53)
    cmp = ox.compare_with_pytorch(net, session, x)
    assert cmp["ort_vs_torch32"] < 20 * max(cmp["eps_scale"], cmp["torch32_vs_torch64"])
    secs, warm = ox.time_session(session, x, runs=3)
    assert secs.shape == (3,) and np.all(secs > 0)


def test_time_torch_runs_on_the_cpu_and_reports_each_pass():
    net = dn.build_denoiser(2, 8, 0, c_io=4)
    secs, warm = ox.time_torch(net, np.zeros((4, 16, 16), np.float32), "cpu", runs=4, warmup=2)
    assert secs.shape == (4,) and warm.shape == (2,) and np.all(secs > 0)
    assert ox.gpu_name("cpu") is None and ox.in_channels(net) == 4


# ---------------------------------------------------------------------------
# End to end: project2.py --part-c on a synthetic scene, with a stand-in detector
# ---------------------------------------------------------------------------

class StandInDetector:
    """Finds one 'cup' in the middle of any image bright enough, scored by its brightness."""
    def eval(self): return self
    def to(self, device): return self
    def parameters(self): yield torch.zeros(1)


def stand_in_detect(model, img, device="cpu", threshold=0.5):
    h, w = img.shape[:2]
    score = min(0.99, 0.3 + float(img.mean()))
    rows = [(47, "cup", score, w * .25, h * .25, w * .75, h * .75)] if score >= threshold else []
    return pd.DataFrame(rows, columns=det.COLUMNS)


def test_part_c_end_to_end_on_a_synthetic_scene(tmp_path, monkeypatch, capsys):
    """A synthetic raw scene and its 'phone JPEG' (the same scene, turned a quarter turn, as a portrait
    shot would be), a freshly initialized DnCNN as the model, an empty calibration folder: Part C exports
    and times the model, runs every version, matches the JPEG's orientation, writes its tables, figure
    and results, and reuses its per-scene results on a rerun."""
    monkeypatch.setattr(project2.cal, "CAL_DIR", tmp_path / "no_calibration")
    monkeypatch.setattr(project2.det, "load_detector", lambda device="cpu": (StandInDetector(), coco.CATEGORIES))
    monkeypatch.setattr(project2.det, "detect", stand_in_detect)
    rng = np.random.default_rng(3)
    gray = gaussian_filter(rng.random((96, 128)), 3)                 # one scene seen by every channel
    gray = 0.05 + 0.5 * (gray - gray.min()) / (gray.max() - gray.min())
    lin = np.stack([gray / g for g in (2.7, 1.0, 1.0, 1.48)])          # a neutral scene before white balance
    planes = np.round(527.45 + lin * (4095 - 527.45)).astype(np.uint16)
    raw = tmp_path / "APC_9999.dng"
    raw.write_bytes(b"")
    monkeypatch.setattr(project2.bu, "load_rggb_planes_dn", lambda p: (planes, "RGGB"))
    monkeypatch.setattr(project2.meta, "raw_metadata", lambda p: types.SimpleNamespace(iso=400))
    rgb = np.repeat(np.repeat(gray, 2, 0), 2, 1)[..., None] ** 0.45 * np.ones(3)
    band = rgb[24:24 + 144]                                            # the central 16:9 band, full width
    cv2.imwrite(str(tmp_path / "APC_9999.JPG"), np.round(np.rot90(band, 1) * 255).astype(np.uint8))
    model = tmp_path / "m.pt"
    lrn.save_model(dn.build_denoiser(lrn.DEPTH, lrn.CHANNELS, 0, c_io=4), model,
                   {"depth": lrn.DEPTH, "channels": lrn.CHANNELS, "c_io": 4})
    out = tmp_path / "out"
    argv = ["--part-c", "--sample-scene", str(raw), "--model", str(model), "--output", str(out),
            "--latency-runs", "2"]
    assert project2.main(argv) == 0
    scenes = pd.read_csv(out / "partC" / "partC_scenes.csv")
    assert scenes.rotation_quarter_turns.iloc[0] == 1 and scenes.orientation_correlation.iloc[0] > 0.9
    assert scenes.jpeg_scale.iloc[0] == pytest.approx(1.0, abs=0.03)       # a portrait 16:9 crop, not a zoom
    assert max(scenes.jpeg_x0.iloc[0], scenes.jpeg_y0.iloc[0]) > 0                         # a crop, not a squash
    summary = pd.read_csv(out / "partC" / "partC_detector_summary.csv").set_index("version")
    assert set(summary.index) == set(project2.DETECTOR_VERSIONS)
    for name in ("partC_dncnn_bayer_vst.onnx", "partC_learned_latency.csv", "partC_detector.txt",
                 "partC_stage_effects.csv", "partC_detections.png"):
        assert (out / "partC" / name).exists(), name
    written = json.loads((out / "results2.json").read_text())
    assert written["export_format"] == "ONNX" and written["latency_image_size_px"] == [256, 192]
    assert written["latency_learned_stage_cpu_ms"][0] > 0 and written["n_detector_scenes"] == 1
    assert written["slowest_stage_name"] in scenes.columns.str[2:].tolist()
    assert "characters wide" not in capsys.readouterr().err
    first = pd.read_csv(out / "partC" / "partC_detector_summary.csv")
    real_versions = project2.detector_versions
    monkeypatch.setattr(project2, "detector_versions", lambda *a, **k: pytest.fail("cache not used"))
    assert project2.main(argv) == 0
    pd.testing.assert_frame_equal(pd.read_csv(out / "partC" / "partC_detector_summary.csv"), first)

    # Regression: a detections file missing a cached scene's rows (as a run that computed some scenes and
    # reused others once left it) must not be trusted: the scene is recomputed, and the summary is unchanged.
    det_csv = out / "partC" / "partC_detections.csv"
    pd.read_csv(det_csv).iloc[0:0].to_csv(det_csv, index=False)
    calls = []
    monkeypatch.setattr(project2, "detector_versions", lambda *a, **k: calls.append(1) or real_versions(*a, **k))
    assert project2.main(argv) == 0
    assert calls == [1]
    pd.testing.assert_frame_equal(pd.read_csv(out / "partC" / "partC_detector_summary.csv"), first)
    assert len(pd.read_csv(det_csv)) == int(first.detections.sum())


def test_detection_pages_cover_every_scene_and_remove_stale_pages(tmp_path):
    """7 scenes at 3 per page: pages 1 (partC_detections.png), 2 and 3; every scene and version
    drawn with all its boxes; a page 4 left from an older run is deleted."""
    import cv2
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    stems = [f"S{k}" for k in range(7)]
    rows = []
    for s in stems:
        for v in project2.DETECTION_FIGURE_VERSIONS:
            cv2.imwrite(str(img_dir / f"{s}_{v.replace(' ', '_')}.jpg"), np.full((60, 80, 3), 128, np.uint8))
            rows += [{"scene": s, "version": v, "label": 47, "name": "cup", "score": 0.9 - 0.01 * i,
                      "x0": 2 + i, "y0": 2, "x1": 20 + i, "y1": 30} for i in range(15)]
    (tmp_path / "partC_detections_4.png").write_bytes(b"stale")
    paths = project2.detection_pages(tmp_path, pd.DataFrame(rows), stems)
    assert [p.name for p in paths] == ["partC_detections.png", "partC_detections_2.png", "partC_detections_3.png"]
    assert all(p.exists() for p in paths) and not (tmp_path / "partC_detections_4.png").exists()
    assert project2.detection_pages(tmp_path, pd.DataFrame(rows), []) == []

