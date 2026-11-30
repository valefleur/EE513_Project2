# EE513_Project2
Build an image processing pipeline

## Project 2: an image signal processor from raw

```bash
uv sync --group learning                 # PyTorch, onnxruntime, torchmetrics (a bare `uv sync` removes them)
uv run python project2.py                # every implemented part; writes results2.json and output/project2/
uv run python project2.py --part0        # demosaicing rescored against the averaged-burst reference
uv run pytest                            # the test suite; synthetic data, no images needed
```

Defaults (image folders, the burst used as ground truth, measured black level and saturation) are
named constants at the top of [`project2.py`](project2.py); flags override them
(`uv run python project2.py --help`). Progress, open questions and the capture list live in
[`misc/PROJECT2_TRACKER.md`](misc/PROJECT2_TRACKER.md).
