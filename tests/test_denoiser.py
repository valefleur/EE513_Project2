"""Tests for my_library/denoiser.py. Run with:  uv run pytest tests -q   (needs the 'learning' group)"""
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

import my_library.denoiser as dn


@pytest.mark.parametrize("c_in,c_out,k", [(1, 4, 3), (1, 48, 3), (48, 48, 3), (32, 1, 3), (3, 16, 5)])
def test_conv_params_formula_matches_pytorch_count(c_in, c_out, k):
    """Analytic: c_out (c_in k^2 + 1), the formula printed in Professor McNames' notebook."""
    assert dn.num_params(nn.Conv2d(c_in, c_out, k)) == dn.conv_params(c_in, c_out, k) == c_out * (c_in * k * k + 1)


def test_assignment_network_has_37_601_parameters():
    """Hand count: 320 + 4 x 9_248 + 289 = 37_601 for six 3x3 layers of 32 channels."""
    net = dn.SmallDnCNN(depth=6, channels=32)
    assert 32 * (1 * 9 + 1) == 320 and 32 * (32 * 9 + 1) == 9_248 and 1 * (32 * 9 + 1) == 289
    assert dn.num_params(net) == dn.dncnn_params(6, 32) == 320 + 4 * 9_248 + 289 == 37_601


@pytest.mark.parametrize("depth,channels", [(2, 8), (3, 16), (6, 32), (10, 48)])
def test_closed_form_total_matches_counted_total_for_other_sizes(depth, channels):
    net = dn.SmallDnCNN(depth, channels)
    assert dn.num_params(net) == dn.dncnn_params(depth, channels)
    assert dn.num_params(net) == sum(t.numel() for t in net.state_dict().values())     # no hidden buffers
    assert sum(isinstance(m, nn.Conv2d) for m in net.body) == depth                     # depth conv layers


def test_forward_keeps_the_image_size_and_returns_input_minus_predicted_noise():
    torch.manual_seed(0)
    net = dn.SmallDnCNN(6, 32)
    y = torch.rand(2, 1, 40, 56)
    out = net(y)
    assert out.shape == y.shape
    assert torch.allclose(out, y - net.body(y))


def test_zero_weights_give_the_identity_because_the_network_predicts_the_noise():
    net = dn.SmallDnCNN(6, 32)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    y = torch.rand(1, 1, 32, 32)
    assert torch.equal(net(y), y)


def test_receptive_field_is_two_depth_plus_one():
    """Analytic: each 3x3 layer extends the reach by 1 pixel per side, so depth 6 sees +-6 pixels (13 x 13).
    A pixel 6 away changes the center output; a pixel 7 away cannot."""
    torch.manual_seed(1)
    net = dn.SmallDnCNN(6, 32)
    with torch.no_grad():                                   # nonzero biases so ReLUs are active
        for m in net.body:
            if isinstance(m, nn.Conv2d):
                m.bias.add_(0.1)
    y = torch.rand(1, 1, 41, 41)
    base = net.body(y)[0, 0, 20, 20]
    for offset, should_change in ((6, True), (7, False)):
        y2 = y.clone()
        y2[0, 0, 20, 20 + offset] += 1.0
        changed = not torch.equal(net.body(y2)[0, 0, 20, 20], base)
        assert changed == should_change


@pytest.mark.parametrize("cuda,mps,expected", [(True, True, "cuda"), (True, False, "cuda"),
                                                (False, True, "mps"), (False, False, "cpu")])
def test_pick_device_follows_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    device, checks = dn.pick_device()
    assert device == expected and checks["cuda"] == cuda and checks["mps"] == mps
    assert checks["torch"] == torch.__version__


def test_mermaid_diagram_describes_the_network_and_its_skip_connection():
    net = dn.SmallDnCNN(6, 32)
    m = dn.mermaid_diagram(net, "t")
    assert m.splitlines()[0] == "flowchart LR" and "%% t" in m
    assert m.count("Conv 3x3, pad 1") == 6 and m.count("+ ReLU") == 5          # no ReLU after the last layer
    assert "1 → 32 maps" in m and "32 → 1 maps" in m and m.count("32 → 32 maps") == 4
    assert "Y --> L1 --> L2 --> L3 --> L4 --> L5 --> L6" in m and "Y -.->" in m  # chain plus skip edge
    params = [int(p.replace(",", "")) for p in __import__("re").findall(r"([\d,]+) params", m)]
    assert sum(params) == dn.num_params(net) == 37_601                         # node labels add up to the total


def test_mermaid_diagram_rejects_unsupported_layers():
    net = dn.SmallDnCNN(3, 8)
    net.body[1] = nn.Tanh()
    with pytest.raises(ValueError):
        dn.mermaid_diagram(net)
