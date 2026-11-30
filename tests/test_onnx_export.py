"""Tests for my_library/onnx_export.py (needs the 'learning' group: torch, onnx, onnxscript, onnxruntime)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

import my_library.denoiser as dn
import my_library.onnx_export as ox


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    net = dn.build_denoiser(6, 32, seed=0)
    path = str(tmp_path_factory.mktemp("onnx") / "net.onnx")
    info = ox.export_denoiser(net, path)
    return net, path, info, ox.load_session(path)


def test_export_makes_one_self_contained_file_with_free_height_and_width(exported, tmp_path):
    net, path, info, session = exported
    assert info["input"] == ("noisy", [1, 1, "height", "width"]) and info["output"] == ("denoised", [1, 1, "height", "width"])
    assert info["external_files"] == []                                       # weights live inside the .onnx
    assert info["ops"] == ["Conv", "Relu"] * 5 + ["Conv", "Sub"] and info["nodes"] == 12
    assert info["size_kb"] > 4 * 37_601 / 1024 * 0.95                          # holds ~37,601 float32 weights
    copied = tmp_path / "moved.onnx"                                           # a bare copy must still load and run
    copied.write_bytes(open(path, "rb").read())
    assert ox.run_onnx(ox.load_session(str(copied)), np.zeros((20, 30))).shape == (20, 30)


@pytest.mark.parametrize("hw", [(64, 64), (33, 47), (120, 80), (1, 9)])
def test_one_file_works_at_any_image_size_and_matches_pytorch_to_float32_rounding(exported, hw):
    net, path, info, session = exported
    image = np.random.default_rng(0).random(hw)
    out = ox.run_onnx(session, image)
    assert out.shape == hw
    r = ox.compare_with_pytorch(net, session, image)
    assert r["ort_vs_torch32"] < 1e-5 and r["ort_vs_torch32"] < 50 * r["eps_scale"]
    # both float32 results sit about as far from the float64 reference as float32 rounding allows
    assert r["ort_vs_torch64"] < 1e-5 and r["torch32_vs_torch64"] < 1e-5


def test_the_float32_yardstick_is_a_few_epsilons_of_the_output_size(exported):
    net, path, info, session = exported
    r = ox.compare_with_pytorch(net, session, np.random.default_rng(1).random((96, 96)))
    assert r["eps_scale"] == pytest.approx(np.finfo(np.float32).eps * r["out_max"])
    assert 0 <= r["torch32_vs_torch64"] <= 100 * r["eps_scale"]


def test_time_session_discards_warmup_runs_and_times_each_pass():
    class FakeSession:
        def __init__(self):
            self.calls = 0

        def run(self, outputs, feed):
            self.calls += 1
            assert feed["noisy"].shape == (1, 1, 8, 8) and feed["noisy"].dtype == np.float32
            return [None]

    s = FakeSession()
    times, warm = ox.time_session(s, np.zeros((8, 8)), runs=10, warmup=1)
    assert s.calls == 11 and times.shape == (10,) and warm.shape == (1,) and np.all(times > 0)


def test_time_session_on_a_real_session_returns_positive_durations(exported):
    net, path, info, session = exported
    times, warm = ox.time_session(session, np.random.default_rng(0).random((64, 64)), runs=3, warmup=1)
    assert times.shape == (3,) and np.all(times > 0) and np.all(times < 60)


def test_hardware_description_names_the_cpu_cores_os_and_provider(exported):
    net, path, info, session = exported
    hw = ox.hardware_description(session)
    assert hw["cpu"] and hw["logical_cores"] >= 1 and hw["os"] and hw["provider"] == "CPUExecutionProvider"
    assert hw["onnxruntime"] != "not installed"
