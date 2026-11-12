#!/usr/bin/env python3
"""Run PaddleOCR layout detection on the bundled exam photo.

The PaddleX cache path must be set before importing PaddleOCR. The demo uses
the project cache configured by the Docker container and writes both a JSON
report and an annotated preview under ``build/`` by default.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping


SCRIPT_DIR = Path(__file__).resolve().parent
# Keep input and output paths rooted in Layout_Analysis whether this script is
# stored there directly or in its model/ subdirectory.
COMPONENT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "model" else SCRIPT_DIR
DEFAULT_INPUT = COMPONENT_DIR / "tests" / "exam_preprocessed.png"
CONTAINER_INPUT = Path(
    "/workspace/proj/exam_hacker/components/pipeline/Layout_Analysis/tests/exam_preprocessed.png"
)
DEFAULT_CACHE = Path("/workspace/proj/AI_models/.paddleocr")
DEFAULT_MODEL = "PP-DocLayout_plus-L"
DEFAULT_THRESHOLD = 0.44
DEFAULT_OUTPUT = COMPONENT_DIR / "build" / "layout_regions.json"
DEFAULT_PREVIEW = COMPONENT_DIR / "build" / "layout_regions.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help=f"input image (default: {DEFAULT_INPUT})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"JSON output path (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW,
                        help=f"annotated image path (default: {DEFAULT_PREVIEW})")
    parser.add_argument("--device", default="gpu:0", help="Paddle device (default: gpu:0)")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"layout model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"minimum layout confidence (default: {DEFAULT_THRESHOLD})")
    parser.add_argument("--merge-bboxes", choices=("small", "large", "union"),
                        default="small",
                        help="overlap handling: keep inner, outer, or all boxes (default: small)")
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_CACHE,
                        help="PaddleX model cache (default: project AI_models cache)")
    return parser.parse_args()


def result_as_mapping(result: Any) -> Mapping[str, Any]:
    """Convert PaddleOCR's prediction result wrapper to a plain mapping."""
    if isinstance(result, Mapping):
        return result

    to_dict = getattr(result, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
        if isinstance(value, Mapping):
            return value

    value = getattr(result, "json", None)
    if callable(value):
        value = value()
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, Mapping):
        return value

    raise TypeError(f"Unsupported layout result type: {type(result).__name__}")


def extract_regions(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract coarse layout boxes from PaddleOCR layout-detection output."""
    if isinstance(payload.get("res"), Mapping):
        payload = payload["res"]
    layout = payload.get("layout_det_res") or payload.get("layout_detection")
    if isinstance(layout, Mapping):
        boxes = layout.get("boxes", [])
    else:
        boxes = []

    # LayoutDetection exposes ``boxes`` directly; PPStructureV3 may expose
    # layout items under one of the named fields below.
    if not boxes:
        boxes = payload.get("boxes", [])
    if not boxes:
        boxes = payload.get("parsing_res_list", [])
    if not boxes:
        boxes = payload.get("layout_res", [])

    regions = []
    for item in boxes:
        if not isinstance(item, Mapping):
            continue
        bbox = (item.get("coordinate") or item.get("bbox") or item.get("block_bbox"))
        label = (item.get("label") or item.get("block_label") or item.get("type")
                 or item.get("category"))
        if bbox is None or label is None:
            continue
        regions.append({
            "type": str(label),
            "bbox": [int(round(float(v))) for v in bbox],
            "confidence": float(item.get("score", item.get("confidence", 0.0))),
        })
    return regions


def main() -> int:
    args = parse_args()
    image_path = args.input.expanduser()
    # The project image may be mounted from the main checkout while this demo
    # is being developed in a Codex worktree.
    if image_path == DEFAULT_INPUT and not image_path.is_file() and CONTAINER_INPUT.is_file():
        image_path = CONTAINER_INPUT
    image_path = image_path.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")
    if not os.environ.get("PADDLE_PDX_CACHE_HOME"):
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(args.model_cache.expanduser().resolve())

    # Import after setting the PaddleX cache variable; PaddleX reads it at
    # module import time. LayoutDetection loads only the layout model, while
    # PPStructureV3 also loads OCR/table models that are outside this demo's
    # scope and need substantially more GPU memory.
    from paddleocr import LayoutDetection
    from PIL import Image, ImageDraw, ImageFont

    pipeline = LayoutDetection(
        model_name=args.model,
        device=args.device,
        threshold=args.threshold,
        layout_merge_bboxes_mode=args.merge_bboxes,
    )
    predictions = pipeline.predict(input=str(image_path))
    if not predictions:
        raise RuntimeError("LayoutDetection returned no prediction result")
    payload = result_as_mapping(predictions[0])
    regions = extract_regions(payload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"image": str(image_path), "regions": regions},
                                      ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=max(14, image.width // 90))
    except OSError:
        font = ImageFont.load_default()
    palette = [(30, 144, 255), (220, 20, 60), (34, 139, 34), (255, 140, 0)]
    for i, region in enumerate(regions):
        x1, y1, x2, y2 = region["bbox"]
        color = palette[i % len(palette)]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, image.width // 700))
        label = f'{region["type"]} {region["confidence"]:.2f}'
        text_box = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle(text_box, fill=color)
        draw.text((x1, y1), label, fill="white", font=font)
    image.save(args.preview)

    print(f"Detected {len(regions)} layout regions")
    for region in regions:
        print(f'{region["type"]:>12}  bbox={region["bbox"]}  confidence={region["confidence"]:.3f}')
    print(f"JSON: {args.output}")
    print(f"Preview: {args.preview}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"Layout analysis failed: {exc}") from exc
