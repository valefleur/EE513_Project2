"""coco.py -- the COCO object classes the pretrained detectors know, and a checker for hand labels.

COCO (Common Objects in Context; T.-Y. Lin et al., ECCV 2014, https://cocodataset.org) has 80
object classes. Its category IDs run 1-90 with gaps, because the paper's list had 91 entries
and 11 were never annotated. torchvision's detectors (Faster R-CNN, RetinaNet, SSD, SSDlite)
output labels on that 1-90 scale, with 0 = background. CATEGORIES below is that list, index =
label, "N/A" in the gaps; tests/test_sample_data.py checks it against
torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]
when torchvision is installed.

Hand labels (the `objects` column of misc/detector_scenes.csv) may be names or 1-90 numbers,
separated by ';'. parse_objects turns either into names and rejects anything not on the list,
so a typo or a wrong number fails loudly instead of silently becoming another class.
Written with help from Claude (Anthropic).
"""
CATEGORIES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter", "bench", "bird",
    "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A",
    "backpack", "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A",
    "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "N/A", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]
NAME_TO_ID = {name: i for i, name in enumerate(CATEGORIES) if name not in ("N/A", "__background__")}


def parse_objects(text):
    """Hand-typed object labels -> sorted list of COCO class names.

    Parameters
    ----------
    text : str, ';'-separated entries, each a class name (case and surrounding spaces ignored)
        or a torchvision label number 1-90. Empty or "none" -> [].

    Returns
    -------
    list of str, sorted, duplicates kept once.

    Raises
    ------
    ValueError naming every entry that is not a COCO class (gap numbers such as 12 included).
    """
    text = (text or "").strip()
    if text.lower() in ("", "none"):
        return []
    names, bad = set(), []
    for item in (t.strip() for t in text.split(";") if t.strip()):
        if item.isdigit():
            i = int(item)
            ok = 0 < i < len(CATEGORIES) and CATEGORIES[i] != "N/A"
            (names.add(CATEGORIES[i]) if ok else bad.append(item))
        elif item.lower() in NAME_TO_ID:
            names.add(item.lower())
        else:
            bad.append(item)
    if bad:
        raise ValueError(f"not COCO classes: {', '.join(bad)}")
    return sorted(names)


def check_scene_objects(df):
    """Problems in a scene table's `objects` column, as (stem, message) pairs; [] if all parse."""
    problems = []
    for stem, text in zip(df["stem"], df["objects"]):
        try:
            parse_objects(text)
        except ValueError as e:
            problems.append((stem, str(e)))
    return problems
