"""Measure pinned upstream mini-pixel-art on CPU; no network calls in this probe."""

import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw


PROMPTS = {
    "wizard": "front-view blue wizard with staff",
    "knight": "side-view knight with sword",
    "slime": "green slime",
    "chest": "wooden treasure chest",
    "potion": "red potion bottle",
    "sword": "silver sword",
    "grass": "top-down grass tile",
}
SEEDS = (0, 1, 2, 3)
SIZE = 16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("model", choices=("m-p1", "m-p2"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.snapshot.resolve()))
    from mini_pixel_art_onnx import OnnxPipeline, words

    start = perf_counter()
    pipeline = OnnxPipeline(args.snapshot, args.model, ["CPUExecutionProvider"])
    load_seconds = perf_counter() - start
    allowed_colors = set(map(tuple, pipeline.palette[1:].tolist()))
    noise = np.stack([
        np.random.default_rng(seed).standard_normal((4, SIZE, SIZE), dtype=np.float32)
        for seed in SEEDS
    ])
    scale = 6
    cell = SIZE * scale
    label_width = 65
    sheet = Image.new("RGB", (label_width + len(SEEDS) * cell, len(PROMPTS) * cell), "#26313a")
    labels = ImageDraw.Draw(sheet)
    rows = {}
    for row, (asset, prompt) in enumerate(PROMPTS.items()):
        labels.text((5, row * cell + cell // 2), asset, fill="white")
        start = perf_counter()
        sprites = pipeline([prompt] * len(SEEDS), noise=noise)
        seconds = perf_counter() - start
        assert sprites.shape == (len(SEEDS), SIZE, SIZE, 4)
        counts = []
        for col, (seed, sprite) in enumerate(zip(SEEDS, sprites)):
            colors = Counter(map(tuple, sprite.reshape(-1, 4).tolist()))
            assert all(a in (0, 255) for _, _, _, a in colors)
            opaque = {(r, g, b) for r, g, b, a in colors if a == 255}
            assert opaque <= allowed_colors
            counts.append(len(opaque))
            image = Image.fromarray(sprite)
            image.save(args.output / f"{asset}-{seed}.png")
            preview = image.resize((cell, cell), Image.Resampling.NEAREST)
            sheet.paste(preview, (label_width + col * cell, row * cell), preview)
        rows[asset] = {
            "prompt": prompt,
            "unknown_words": sorted(set(words(prompt)) - pipeline.vocab.keys()),
            "batch_seconds": round(seconds, 3),
            "opaque_colors": counts,
        }

    repeat = pipeline([PROMPTS["grass"]] * len(SEEDS), noise=noise)
    assert np.array_equal(repeat, sprites), "same batch repeated on CPU produced different pixels"
    sheet.save(args.output / "contact-sheet.png")
    report = {
        "model": args.model,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "providers": pipeline.sess.get_providers(),
        "sampler": pipeline.sampler,
        "load_seconds": round(load_seconds, 3),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "seeds": SEEDS,
        "repeat_exact_rgba": True,
        "assets": rows,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
