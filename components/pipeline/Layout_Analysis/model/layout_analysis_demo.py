#!/usr/bin/env python3
"""Run PaddleOCR layout detection on an exam image.

The PaddleX cache path must be set before importing PaddleOCR. The demo uses
the project cache configured by the Docker container. Reports and iteration
debug files are written beside the input image.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping


SCRIPT_DIR = Path(__file__).resolve().parent
# Keep test assets addressable relative to Layout_Analysis when this script is
# run from its model/ subdirectory.
COMPONENT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "model" else SCRIPT_DIR
DEFAULT_INPUT = COMPONENT_DIR / "tests" / "exam_preprocessed.png"
CONTAINER_INPUT = Path(
    "/workspace/proj/exam_hacker/components/pipeline/Layout_Analysis/tests/exam_preprocessed.png"
)
DEFAULT_CACHE = Path("/workspace/proj/AI_models/.paddleocr")
DEFAULT_MODEL = "PP-DocLayout_plus-L"
DEFAULT_LAYOUT_CONFIDENCE = 0.44
DEFAULT_OVERLAP_THRESHOLD = 0.8


## @brief output_token Sanitizes a model name for use in output filenames.
## @param value Model name to convert.
## @return A filename-safe token containing alphanumeric characters, hyphens,
##         underscores, and periods.
def output_token(value: str) -> str:
    """Make model names safe to use in output filenames."""
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)


## @brief output_paths Builds the report, preview, and iteration-debug paths.
## @param image_path Input image whose directory and stem anchor all outputs.
## @param model Layout model name used in the output suffix.
## @param threshold Confidence threshold included in the output suffix.
## @param merge_bboxes Box-merging mode included in the output suffix.
## @return A tuple of JSON report path, preview path, and debug directory path.
def output_paths(image_path: Path, model: str, threshold: float,
                 merge_bboxes: str) -> tuple[Path, Path, Path]:
    stem = image_path.stem
    suffix = f"{output_token(model)}_{threshold:g}_{merge_bboxes}"
    return (
        image_path.with_name(f"{stem}_out_{suffix}.json"),
        image_path.with_name(f"{stem}_preview_{suffix}.png"),
        image_path.with_name(f"{stem}_iteration_{suffix}"),
    )


## @brief parse_args Parses command-line options for the layout-analysis demo.
## @return An argparse namespace containing model, device, threshold, and input settings.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help=f"input image (default: {DEFAULT_INPUT})")
    parser.add_argument("--device", default="gpu:0", help="Paddle device (default: gpu:0)")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"layout model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--layout-confidence", type=float,
                        default=DEFAULT_LAYOUT_CONFIDENCE,
                        help=("minimum layout confidence "
                              f"(default: {DEFAULT_LAYOUT_CONFIDENCE})"))
    parser.add_argument("--overlap-threshold", type=float,
                        default=DEFAULT_OVERLAP_THRESHOLD,
                        help=("reject a candidate when its intersection area with "
                              "a previous-iteration box, divided by that old box's "
                              f"area, exceeds this value (default: {DEFAULT_OVERLAP_THRESHOLD})"))
    parser.add_argument("--merge-bboxes", choices=("small", "large", "union"),
                        default="small",
                        help="overlap handling: keep inner, outer, or all boxes (default: small)")
    parser.add_argument("--iteration-num", type=int, default=5,
                        help="maximum detect-and-mask iterations (default: 5)")
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_CACHE,
                        help="PaddleX model cache (default: project AI_models cache)")
    return parser.parse_args()


## @brief result_as_mapping Converts a PaddleOCR prediction wrapper to a mapping.
## @param result PaddleOCR mapping, wrapper, or JSON-encoded result.
## @return A mapping containing the prediction payload.
## @throws TypeError If the result cannot be converted to a mapping.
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


## @brief extract_regions Extracts layout labels, boxes, and confidence scores.
## @param payload PaddleOCR prediction payload.
## @return Region dictionaries with type, integer bbox, and confidence fields.
## @details Checks the current LayoutDetection result fields, then compatible fields
##          emitted by related PaddleOCR layout pipelines.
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


## @brief overlap_over_previous_area Computes overlap normalized by the old box area.
## @param new_bbox Candidate box found in the current iteration.
## @param old_bbox Box accepted in the preceding iteration.
## @return Intersection area divided by old-box area, or zero when the old box is empty.
def overlap_over_previous_area(new_bbox: list[int], old_bbox: list[int]) -> float:
    """Return intersection(new, old) divided by the previous box's area."""
    new_x1, new_y1, new_x2, new_y2 = new_bbox
    old_x1, old_y1, old_x2, old_y2 = old_bbox
    old_area = max(0, old_x2 - old_x1) * max(0, old_y2 - old_y1)
    if old_area == 0:
        return 0.0
    intersection_width = max(0, min(new_x2, old_x2) - max(new_x1, old_x1))
    intersection_height = max(0, min(new_y2, old_y2) - max(new_y1, old_y1))
    return (intersection_width * intersection_height) / old_area


def main() -> int:
    args = parse_args()
    image_path = args.input.expanduser()
    if not image_path.is_absolute() and not image_path.is_file():
        component_relative = COMPONENT_DIR / image_path
        if component_relative.is_file():
            image_path = component_relative
    # The project image may be mounted from the main checkout while this demo
    # is being developed in a Codex worktree.
    if image_path == DEFAULT_INPUT and not image_path.is_file() and CONTAINER_INPUT.is_file():
        image_path = CONTAINER_INPUT
    image_path = image_path.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")
    if args.iteration_num < 1:
        raise ValueError("--iteration-num must be at least 1")
    if not 0.0 <= args.overlap_threshold <= 1.0:
        raise ValueError("--overlap-threshold must be between 0 and 1")
    output_path, preview_path, iteration_dir = output_paths(
        image_path, args.model, args.layout_confidence, args.merge_bboxes)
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
        threshold=args.layout_confidence,
        layout_merge_bboxes_mode=args.merge_bboxes,
    )
    original_image = Image.open(image_path).convert("RGB")
    working_image = original_image.copy()
    all_regions: list[dict[str, Any]] = []
    previous_iteration_regions: list[dict[str, Any]] = []
    iterations_run = 0
    iteration_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="layout-analysis-") as temp_dir:
        working_path = Path(temp_dir) / "working.png"
        for iteration in range(1, args.iteration_num + 1):
            stem = f"iteration_{iteration:02d}"
            input_debug_path = iteration_dir / f"{stem}_input.png"
            predictions_debug_path = iteration_dir / f"{stem}_predictions.png"
            masked_debug_path = iteration_dir / f"{stem}_masked.png"
            summary_path = iteration_dir / f"{stem}.json"

            # Predict on the progressively masked working copy. Keep the
            # original image intact for the final annotated preview.
            working_image.save(working_path)
            working_image.save(input_debug_path)
            predictions = pipeline.predict(input=str(working_path))
            iterations_run = iteration
            if not predictions:
                working_image.save(predictions_debug_path)
                working_image.save(masked_debug_path)
                summary_path.write_text(json.dumps({
                    "iteration": iteration,
                    "status": "no_prediction_result",
                    "candidate_count": 0,
                    "new_box_count": 0,
                    "candidates": [],
                    "new_regions": [],
                }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(f"Iteration {iteration}: no prediction result; stopping")
                break

            candidates = extract_regions(result_as_mapping(predictions[0]))
            new_regions = []
            candidate_debug = []
            for region in candidates:
                raw_bbox = region["bbox"]
                x1, y1, x2, y2 = region["bbox"]
                x1 = max(0, min(working_image.width - 1, x1))
                y1 = max(0, min(working_image.height - 1, y1))
                x2 = max(0, min(working_image.width - 1, x2))
                y2 = max(0, min(working_image.height - 1, y2))
                if x2 < x1 or y2 < y1:
                    candidate_debug.append({
                        **region,
                        "bbox": raw_bbox,
                        "accepted": False,
                        "reason": "invalid_bbox",
                    })
                    continue

                overlap_values = [
                    (overlap_over_previous_area([x1, y1, x2, y2], old["bbox"]), old)
                    for old in previous_iteration_regions
                ]
                max_overlap, overlapping_previous = max(
                    overlap_values, key=lambda pair: pair[0], default=(0.0, None))
                if max_overlap > args.overlap_threshold:
                    candidate_debug.append({
                        **region,
                        "bbox": [x1, y1, x2, y2],
                        "accepted": False,
                        "reason": "overlaps_previous_iteration_box",
                        "overlap_ratio": max_overlap,
                        "previous_bbox": overlapping_previous["bbox"],
                    })
                    continue
                region["bbox"] = [x1, y1, x2, y2]
                region["iteration"] = iteration
                new_regions.append(region)
                candidate_debug.append({
                    **region,
                    "accepted": True,
                    "reason": "new_box",
                    "max_overlap_ratio": max_overlap,
                })

            # Save all raw candidates with their accept/reject decisions so
            # duplicate suppression can be inspected during debugging.
            prediction_image = working_image.copy()
            prediction_draw = ImageDraw.Draw(prediction_image)
            for item in candidate_debug:
                box = item.get("bbox")
                if not box or len(box) != 4:
                    continue
                color = (0, 150, 0) if item["accepted"] else (220, 30, 30)
                prediction_draw.rectangle(tuple(box), outline=color,
                                          width=max(2, working_image.width // 700))
            prediction_image.save(predictions_debug_path)

            if not new_regions:
                working_image.save(masked_debug_path)
                summary_path.write_text(json.dumps({
                    "iteration": iteration,
                    "status": "no_new_boxes",
                    "candidate_count": len(candidates),
                    "new_box_count": 0,
                    "candidates": candidate_debug,
                    "new_regions": [],
                }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(f"Iteration {iteration}: no new boxes; stopping early")
                break

            print(f"Iteration {iteration}: detected {len(new_regions)} new boxes")
            all_regions.extend(new_regions)
            working_draw = ImageDraw.Draw(working_image)
            for region in new_regions:
                box = tuple(region["bbox"])
                working_draw.rectangle(box, fill="white")
            previous_iteration_regions = new_regions
            working_image.save(masked_debug_path)
            summary_path.write_text(json.dumps({
                "iteration": iteration,
                "status": "boxes_masked",
                "candidate_count": len(candidates),
                "new_box_count": len(new_regions),
                "candidates": candidate_debug,
                "new_regions": new_regions,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    regions = all_regions

    report = {
        "image": str(image_path),
        "model": args.model,
        "layout_confidence": args.layout_confidence,
        "overlap_threshold": args.overlap_threshold,
        "merge_bboxes": args.merge_bboxes,
        "iteration_num": args.iteration_num,
        "iterations_run": iterations_run,
        "iteration_debug_dir": str(iteration_dir),
        "regions": regions,
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

    image = original_image.copy()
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
    image.save(preview_path)

    print(f"Detected {len(regions)} layout regions")
    for region in regions:
        print(f'{region["type"]:>12}  iteration={region["iteration"]}  '
              f'bbox={region["bbox"]}  confidence={region["confidence"]:.3f}')
    print(f"Iterations run: {iterations_run} (max {args.iteration_num})")
    print(f"Iteration debug files: {iteration_dir}")
    print(f"JSON: {output_path}")
    print(f"Preview: {preview_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"Layout analysis failed: {exc}") from exc
