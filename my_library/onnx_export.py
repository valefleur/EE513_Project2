"""onnx_export.py -- export a denoiser to ONNX, run it with onnxruntime, compare it with PyTorch, time it.

ONNX is a file format for a trained network: the graph of operations (here Conv, Relu, Sub) plus the
weights. onnxruntime is a separate engine that runs such a file without PyTorch, in the same Python
process (no server, no second shell). The export is the step Project 2 Part C builds on.

onnx and onnxruntime are imported once at the top; if they are missing the functions raise an ImportError
that says how to install them, so scripts that do not use ONNX still run.
"""
import contextlib
import copy
import inspect
import io
import os
import platform
import subprocess
import time

import numpy as np
import torch

try:
    import onnx
    import onnxruntime as ort
except ImportError:                      # reported by _require() when ONNX is actually used
    onnx = ort = None

INPUT_NAME, OUTPUT_NAME = "noisy", "denoised"


def in_channels(net):
    """Input channels of a SmallDnCNN-style network: those of its first convolution (1 for HW7, 4 for Part B)."""
    return next(m for m in net.modules() if isinstance(m, torch.nn.Conv2d)).in_channels


def _batch(image):
    """(H, W) -> (1, 1, H, W); (C, H, W) -> (1, C, H, W); float32 and contiguous."""
    x = np.ascontiguousarray(image, np.float32)
    return x[None, None] if x.ndim == 2 else x[None]


def _require():
    if onnx is None or ort is None:
        raise ImportError("onnx and onnxruntime are needed here: run `uv sync --group learning` "
                          "(the learning group lists onnx, onnxscript and onnxruntime).")


def export_denoiser(net, path, example_hw=(64, 64)):
    """Export a SmallDnCNN-style network to a single ONNX file whose height and width are free.

    Uses torch.onnx.export(..., dynamo=True): PyTorch traces the network with torch.export, translates the
    graph to ONNX operators, and optimizes it. The input dimensions 2 (height) and 3 (width) are marked
    dynamic (1 to 16384), so the file accepts any image size; the batch size and the channel count (that of
    the network's first convolution: 1 in HW7, 4 Bayer planes in Project 2 Part C) stay fixed.
    The weights are saved INSIDE the .onnx file (external_data=False): by default the exporter writes them
    to a second file, name.onnx.data, and a copied .onnx would then fail to load. The network is exported
    on the CPU from a copy, so the caller's network (possibly on a GPU) is untouched.

    Parameters
    ----------
    net : the trained network.
    path : output .onnx path.
    example_hw : size of the tracing example.

    Returns dict from describe_onnx(path).
    """
    _require()
    cpu_net = copy.deepcopy(net).cpu().eval()
    arg = list(inspect.signature(cpu_net.forward).parameters)[0]         # the name dynamic_shapes must use
    height = torch.export.Dim("height", min=1, max=16384)
    width = torch.export.Dim("width", min=1, max=16384)
    log = io.StringIO()                                                  # the exporter is chatty; keep its log
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            program = torch.onnx.export(cpu_net, (torch.rand(1, in_channels(cpu_net), *example_hw),), dynamo=True,
                                        input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                                        dynamic_shapes={arg: {2: height, 3: width}})
    except Exception as err:
        raise RuntimeError(f"ONNX export failed: {err}\n--- exporter log ---\n{log.getvalue()[-2000:]}") from err
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    program.save(path, external_data=False)
    return describe_onnx(path)


def describe_onnx(path):
    """Validate an ONNX file with onnx.checker and summarize it.

    Returns dict: opset, nodes, ops (operator names in order), size_kb, input and output (name, shape) where a
    free dimension is shown by its name, and external_files (other files the model needs; [] if self-contained).
    """
    _require()
    model = onnx.load(path)
    onnx.checker.check_model(model)
    shape = lambda t: [d.dim_param or d.dim_value for d in t.type.tensor_type.shape.dim]
    external = [t.name for t in model.graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL]
    return {"opset": model.opset_import[0].version, "nodes": len(model.graph.node),
            "ops": [n.op_type for n in model.graph.node], "size_kb": os.path.getsize(path) / 1024,
            "input": (model.graph.input[0].name, shape(model.graph.input[0])),
            "output": (model.graph.output[0].name, shape(model.graph.output[0])), "external_files": external}


def load_session(path, threads=0, providers=("CPUExecutionProvider",)):
    """Open an ONNX file in onnxruntime. threads = 0 lets onnxruntime pick (usually every core).

    providers: execution providers in order of preference; the default is the CPU only. On a Mac,
    ("CoreMLExecutionProvider", "CPUExecutionProvider") hands what Core ML supports to the GPU / Neural
    Engine and the rest to the CPU (session.get_providers() says what was actually used).
    """
    _require()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(path, sess_options=options, providers=list(providers))


def run_onnx(session, image):
    """Run a float image, (H, W) or (C, H, W), through an onnxruntime session built from export_denoiser;
    returns float32 of the same shape."""
    out = session.run([OUTPUT_NAME], {INPUT_NAME: _batch(image)})[0][0]
    return out[0] if np.ndim(image) == 2 else out


def compare_with_pytorch(net, session, image):
    """Largest absolute differences between onnxruntime, PyTorch float32 and PyTorch float64 on one input.

    Why three: onnxruntime and PyTorch both compute in 32-bit floats but sum a convolution's products in
    different orders and with different kernels, so their results differ by rounding, not by error. How big
    should that be? About how far a float32 computation is from the exact answer: so PyTorch float64 (same
    weights, same input values) serves as the near-exact reference and
        |torch32 - torch64|  is the size of float32's own rounding error for this network and input.
    The ONNX-vs-PyTorch difference should be about that size (not zero, and not much larger). One unit of
    float32 relative rounding is eps = 2^-23 = 1.19e-7 (about 6e-8 per half unit), times the output size.

    Returns dict (all floats): ort_vs_torch32, torch32_vs_torch64, ort_vs_torch64, out_max (largest |output|),
    eps_scale (float32 epsilon times out_max).
    """
    x = torch.from_numpy(_batch(image))
    net32 = copy.deepcopy(net).cpu().float().eval()
    net64 = copy.deepcopy(net).cpu().double().eval()
    pick = (lambda y: y[0, 0]) if np.ndim(image) == 2 else (lambda y: y[0])
    with torch.no_grad():
        y32 = pick(net32(x)).numpy()
        y64 = pick(net64(x.double())).numpy()
    y_ort = run_onnx(session, image)
    out_max = float(np.abs(y32).max())
    return {"ort_vs_torch32": float(np.abs(y_ort - y32).max()), "torch32_vs_torch64": float(np.abs(y32 - y64).max()),
            "ort_vs_torch64": float(np.abs(y_ort - y64).max()), "out_max": out_max,
            "eps_scale": float(np.finfo(np.float32).eps * out_max)}


def time_session(session, image, runs=10, warmup=1):
    """Time `runs` forward passes through an onnxruntime session after `warmup` passes that are thrown away.

    The first call is slower (memory allocation, choosing kernels), which is why it is discarded. Each pass is
    timed with time.perf_counter around session.run, the output is copied out so the whole pass is included.

    Returns (seconds, warmup_seconds): arrays of shape (runs,) and (warmup,).
    """
    feed = {INPUT_NAME: _batch(image)}

    def one():
        start = time.perf_counter()
        session.run([OUTPUT_NAME], feed)
        return time.perf_counter() - start

    warm = np.array([one() for _ in range(warmup)])
    return np.array([one() for _ in range(runs)]), warm


def time_torch(net, image, device, runs=10, warmup=1):
    """Time `runs` forward passes of the PyTorch network on `device` ("cpu", "mps" or "cuda") after `warmup`.

    The GPU path for Part C: onnxruntime has no Apple-GPU provider of its own, so the GPU latency is the
    same trained network run by PyTorch on MPS (or CUDA). GPUs run asynchronously, so each pass is
    bracketed by a synchronize: without it the timer would stop when the work is queued, not when it is
    done. The input is moved to the device once, outside the timing (as a deployed stage keeps its
    buffers on the GPU); the copy back is not timed either.

    Returns (seconds, warmup_seconds): arrays of shape (runs,) and (warmup,).
    """
    sync = {"mps": lambda: torch.mps.synchronize(), "cuda": lambda: torch.cuda.synchronize()}.get(str(device), lambda: None)
    model = copy.deepcopy(net).to(device).eval()
    x = torch.from_numpy(_batch(image)).to(device)

    def one():
        sync()
        start = time.perf_counter()
        with torch.no_grad():
            model(x)
        sync()
        return time.perf_counter() - start

    warm = np.array([one() for _ in range(warmup)])
    return np.array([one() for _ in range(runs)]), warm


def gpu_name(device):
    """A readable name for the PyTorch device used for GPU timing, or None for the CPU."""
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    if device == "mps":
        return f"Apple GPU via PyTorch MPS ({_cpu_model()})"
    return None


def _cpu_model():
    """Best available CPU name: sysctl on macOS, /proc/cpuinfo on Linux, platform.processor() otherwise."""
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=5).stdout.strip() or platform.processor()
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def hardware_description(session=None):
    """What a timing belongs to: CPU model, logical cores, OS, Python, onnxruntime version and execution provider."""
    info = {"cpu": _cpu_model(), "logical_cores": os.cpu_count(), "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(), "python": platform.python_version(),
            "onnxruntime": getattr(ort, "__version__", "not installed")}
    if session is not None:
        info["provider"] = session.get_providers()[0]
    return info
