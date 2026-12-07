"""detector.py -- Project 2 Part C: does the picture my pipeline makes help a machine that looks at it?

A pretrained COCO detector (torchvision Faster R-CNN, ResNet-50 FPN v2) is run on several versions of
each detector scene: the phone's own JPEG, my pipeline's output, a minimally processed raw path (black
level, shading, white balance, demosaic and nothing else), and my pipeline with one display stage left
out. Detections above one fixed confidence threshold are kept and compared.

None of these is ground truth (the assignment says so). Two references are used, for different questions:
  phone JPEG     how far my output agrees with a tuned commercial ISP, box for box (same class, IoU > 0.5)
  hand labels    which COCO classes are actually in each scene (misc/detector_scenes.csv, `objects`):
                 the fraction of them found is a weak ground truth of presence, independent of any ISP

Images are shrunk so the long side is DETECT_LONG_SIDE, then every version of a scene is turned and
cropped to exactly what the phone's JPEG shows (find_alignment, to_reference_frame): the raw frame is
the whole 4:3 sensor in sensor orientation, while the JPEG is upright and may be cropped (16:9) or
zoomed. Faster R-CNN resizes its input to an 800-px short side internally, so detail beyond that
never reaches it, and the smaller copy saves memory.

Assignment text paraphrased from Prof. James McNames' Project 2 assignment, Part C. The COCO class list
is in my_library.coco. Written with help from Claude (Anthropic).
"""
import cv2
import numpy as np
import pandas as pd
import torch

import my_library.coco as coco

try:                                     # torchvision is in the learning group
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
except ImportError:                      # pragma: no cover
    fasterrcnn_resnet50_fpn_v2 = FasterRCNN_ResNet50_FPN_V2_Weights = None

MODEL_NAME = "torchvision fasterrcnn_resnet50_fpn_v2 (COCO, DEFAULT weights)"
THRESHOLD = 0.5          # one fixed confidence threshold for every version (Q5)
MATCH_IOU = 0.5          # a detection matches another if same class and IoU above this
DETECT_LONG_SIDE = 1344  # px; >= what Faster R-CNN keeps after its own 800-px resize
COLUMNS = ["label", "name", "score", "x0", "y0", "x1", "y1"]


# ---------------------------------------------------------------------------
# Running the detector
# ---------------------------------------------------------------------------

def load_detector(device="cpu"):
    """The pretrained Faster R-CNN on `device`, in eval mode, and its category names.

    Weights download on first use (~170 MB). Its low internal score cut (0.05) is kept so that the fixed
    THRESHOLD is applied in one visible place (detect). The category list must equal coco.CATEGORIES
    (the hand labels are checked against that list), and that is asserted here.
    """
    if fasterrcnn_resnet50_fpn_v2 is None:
        raise ImportError("torchvision is needed for the detector: run `uv sync --group learning`")
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    cats = list(weights.meta["categories"])
    assert cats == coco.CATEGORIES, "the detector's classes differ from my_library.coco.CATEGORIES"
    model = fasterrcnn_resnet50_fpn_v2(weights=weights).eval()
    return model.to(device), cats


def detect(model, img, device="cpu", threshold=THRESHOLD):
    """Detections in one RGB image (H, W, 3) in [0, 1], above `threshold`, as a DataFrame.

    torchvision's detectors take a list of (3, H, W) float tensors in [0, 1] and normalize them
    themselves. If an operation is missing on the GPU backend (some detection ops on older MPS), the
    call is repeated on the CPU and the model stays there.

    Returns
    -------
    DataFrame with COLUMNS: label (torchvision COCO id 1-90), name, score, box x0 y0 x1 y1 (pixels).
    """
    x = torch.from_numpy(np.ascontiguousarray(np.clip(img, 0, 1).transpose(2, 0, 1), np.float32))
    try:
        with torch.no_grad():
            out = model([x.to(device)])[0]
    except (RuntimeError, NotImplementedError):
        model.to("cpu")
        with torch.no_grad():
            out = model([x])[0]
    keep = out["scores"] >= threshold
    boxes = out["boxes"][keep].cpu().numpy().reshape(-1, 4)
    labels = out["labels"][keep].cpu().numpy().astype(int)
    df = pd.DataFrame({"label": labels, "name": [coco.CATEGORIES[i] for i in labels],
                       "score": out["scores"][keep].cpu().numpy().astype(float)})
    df[["x0", "y0", "x1", "y1"]] = boxes if len(boxes) else np.empty((0, 4))
    return df[COLUMNS]


def model_device(model):
    """Where the model's weights are now (detect may have moved it to the CPU)."""
    return str(next(model.parameters()).device)


# ---------------------------------------------------------------------------
# Getting the versions into one frame of reference
# ---------------------------------------------------------------------------

def read_jpeg(path):
    """The phone's JPEG as RGB float32 in [0, 1], rotated as it displays (cv2 applies the EXIF orientation)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def shrink(img, long_side=DETECT_LONG_SIDE):
    """Area-average resize so the longer side is long_side (never enlarges)."""
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return np.asarray(img, np.float32)
    return cv2.resize(np.asarray(img, np.float32), (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


ALIGN_METHOD = "rotate, zoom, crop (template matching)"    # recorded per scene; a change invalidates the cache
WORK_WIDTH = 336         # px: the phone JPEG's width for the coarse search (1344 / 4)
WIDTH_RATIOS = np.geomspace(1.0, 4.0, 60)   # my turned width / the JPEG's width, tried in the search


def _gray(img, sigma):
    """Mean of the color channels, lightly blurred: tone curves and noise differ between versions."""
    g = np.asarray(img, np.float32).mean(-1)
    return cv2.GaussianBlur(g, (0, 0), sigma) if sigma else g


def find_alignment(img, ref, ratios=WIDTH_RATIOS, work_width=WORK_WIDTH):
    """Where the phone JPEG `ref` sits in my image `img`: quarter turns, zoom and crop offset.

    The raw file is in sensor orientation and covers the whole 4:3 sensor; the phone's JPEG is upright
    and may be a crop of it (Lightroom's 16:9 setting keeps the full width; a digitally zoomed shot
    keeps a smaller centered region). For each quarter turn k and width ratio z (WIDTH_RATIOS), my
    turned image is resized so its width is z times the JPEG's, and the JPEG is slid over it
    (cv2.matchTemplate, normalized correlation of mean-removed gray values, which ignores the two
    images' different tone curves). Coarse search at work_width; then, at full size, every integer
    width within ~1.5% of the coarse one is tried with the offset searched a few pixels around the
    coarse position, so the crop is placed to the pixel. Combinations where the JPEG does not fit
    inside the resized image are skipped.

    Returns
    -------
    dict with
        k            quarter turns (0..3)
        width_ratio  width of my turned image, resized to the JPEG's pixel scale, / the JPEG's width:
                     how much wider than the JPEG's view my frame is (1 for a full-width 16:9
                     landscape crop, 4/3 for the same crop of a portrait shot)
        scale        magnification applied to my image to reach the JPEG's pixel scale: 1 when both
                     were shrunk from the same sensor width, > 1 for a digitally zoomed JPEG
        x0, y0       the JPEG's top-left corner in my turned, rescaled image (JPEG pixels)
        corr         the best normalized correlation; low means no trustworthy match
    """
    hr, wr = ref.shape[:2]
    f = work_width / wr
    ref_small = _gray(cv2.resize(np.asarray(ref, np.float32), (work_width, round(hr * f)),
                                 interpolation=cv2.INTER_AREA), 1.0)
    best = {"k": 0, "width_ratio": 1.0, "scale": 1.0, "x0": 0, "y0": 0, "corr": -np.inf}
    for k in range(4):
        rot = np.ascontiguousarray(np.rot90(img, k))
        for z in ratios:
            w = round(work_width * z)
            h = round(rot.shape[0] * w / rot.shape[1])
            if w < ref_small.shape[1] or h < ref_small.shape[0]:
                continue
            cand = _gray(cv2.resize(rot, (w, h), interpolation=cv2.INTER_AREA), 1.0)
            _, c, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(cand, ref_small, cv2.TM_CCOEFF_NORMED))
            if c > best["corr"]:
                best = {"k": k, "width_ratio": float(z), "scale": round(wr * z) / rot.shape[1],
                        "x0": round(x / f), "y0": round(y / f), "corr": float(c)}
    if not np.isfinite(best["corr"]):
        return best
    # Refine at full size: every integer width within a few pixels of the coarse one (the coarse grid
    # steps by ~2.4% in width), and the offset within a few pixels of the coarse position.
    rot_w = np.rot90(img, best["k"]).shape[1]
    w0, pad, ref_g = round(wr * best["width_ratio"]), round(2 / f) + 2, _gray(ref, 0)
    step = max(4, round(0.015 * w0))
    fine = None
    for w in range(max(w0 - step, wr), w0 + step + 1):
        full = resized_turn(img, best["k"], w / wr, wr)
        x_lo, y_lo = max(round(best["x0"] * w / w0) - pad, 0), max(round(best["y0"] * w / w0) - pad, 0)
        region = full[y_lo:y_lo + hr + 2 * pad, x_lo:x_lo + wr + 2 * pad]
        if region.shape[0] < hr or region.shape[1] < wr:
            continue
        _, c, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(_gray(region, 0), ref_g, cv2.TM_CCOEFF_NORMED))
        if fine is None or c > fine["corr"]:
            fine = {"k": best["k"], "width_ratio": w / wr, "scale": w / rot_w, "x0": x_lo + x, "y0": y_lo + y,
                    "corr": float(c)}
    return fine if fine is not None else best


def resized_turn(img, k, width_ratio, ref_width):
    """img turned by k quarter turns and resized so its width is width_ratio x ref_width (no resampling
    when that is already its width)."""
    rot = np.ascontiguousarray(np.rot90(img, k))
    w = round(ref_width * width_ratio)
    if w == rot.shape[1]:
        return rot
    return cv2.resize(rot, (w, round(rot.shape[0] * w / rot.shape[1])), interpolation=cv2.INTER_AREA)


def to_reference_frame(img, align, shape):
    """My image cut to exactly what the phone JPEG shows: turned, resized by the zoom, cropped to `shape`.

    Same geometry for every version of a scene (it is found once, on "my ISP"), so detections in any
    version and in the JPEG are in the same pixel coordinates. Nothing is stretched: the aspect ratio
    is kept and the parts of the sensor outside the JPEG are cut away.
    """
    full = resized_turn(img, align["k"], align["width_ratio"], shape[1])
    y0, x0 = align["y0"], align["x0"]
    out = full[y0:y0 + shape[0], x0:x0 + shape[1]]
    if out.shape[:2] != tuple(shape):
        raise ValueError(f"crop {out.shape[:2]} at ({y0}, {x0}) does not fit {shape} in an image of {full.shape[:2]}")
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------------------
# Comparing detections
# ---------------------------------------------------------------------------

def iou_matrix(a, b):
    """Intersection over union of every box in a (n, 4) with every box in b (m, 4), as x0 y0 x1 y1.

    IoU = area(A and B) / (area(A) + area(B) - area(A and B)). Same convention as torchvision.ops.box_iou
    (continuous coordinates, no +1), which tests/test_detector.py checks it against.
    """
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_count(a, b, iou=MATCH_IOU):
    """Number of one-to-one matches between two detection sets: same class and IoU > `iou`.

    Greedy in descending score of `a` (as COCO evaluation matches detections): each detection of a takes
    the unmatched detection of b of the same class with the highest IoU, if that IoU exceeds the limit.
    """
    if len(a) == 0 or len(b) == 0:
        return 0
    m = iou_matrix(a[["x0", "y0", "x1", "y1"]].to_numpy(), b[["x0", "y0", "x1", "y1"]].to_numpy())
    m[a["label"].to_numpy()[:, None] != b["label"].to_numpy()[None, :]] = 0.0
    taken, n = np.zeros(len(b), bool), 0
    for i in np.argsort(-a["score"].to_numpy(), kind="stable"):
        row = np.where(taken, 0.0, m[i])
        j = int(np.argmax(row))
        if row[j] > iou:
            taken[j], n = True, n + 1
    return n


def agreement(a, b, iou=MATCH_IOU):
    """Symmetric agreement of two detection sets: 2 x matches / (n_a + n_b) (the Dice / F1 score).

    1 = the same objects, same classes, boxes overlapping by more than `iou`; 0 = nothing in common.
    NaN when neither found anything (there is nothing to agree on), so such a scene is left out of the
    mean rather than counted as perfect agreement.
    """
    if len(a) + len(b) == 0:
        return float("nan")
    return 2 * match_count(a, b, iou) / (len(a) + len(b))


def labels_found(dets, objects_text):
    """Fraction of the hand-labeled COCO classes in a scene that the detections include (any box).

    NaN when the scene has no labels. Classes are compared by name; labels are parsed (and validated) by
    coco.parse_objects.
    """
    want = set(coco.parse_objects(objects_text))
    if not want:
        return float("nan")
    return len(want & set(dets["name"])) / len(want)


def scene_mean_se(values):
    """Mean over scenes and its standard error (sd / sqrt(n)), NaNs left out; se is NaN below 2 scenes."""
    v = pd.Series(values, dtype=float).dropna()
    if v.empty:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def confidence_mean_se(dets):
    """Mean confidence as the mean of per-scene means, with its standard error over scenes (review R16).

    Detections in one scene are not independent (same lighting, same noise, often the same object found
    twice), so the scene is the unit: the estimate and its uncertainty both come from the per-scene
    means, sd / sqrt(n_scenes). (Pooling over detections would weight busy scenes more than the standard
    error assumes.) Scenes with no detections above the threshold have no confidence and drop out.

    Read with care: only detections above the threshold are averaged, so this is a conditional mean. A
    version that finds only the easy objects scores high (the minimal raw path does), so it is not a
    measure of how well a version serves the detector; agreement and labels found are.
    dets: DataFrame with columns scene and score.

    Returns
    -------
    (mean, se, n_scenes)
    """
    if dets.empty:
        return float("nan"), float("nan"), 0
    per_scene = dets.groupby("scene")["score"].mean()
    se = float(per_scene.std(ddof=1) / np.sqrt(len(per_scene))) if len(per_scene) > 1 else float("nan")
    return float(per_scene.mean()), se, int(len(per_scene))
