#!/usr/bin/env python3
"""Persistent PaddleOCR LayoutDetection worker used by the C++ component.

stdout protocol: READY; then for each input image path, OK<TAB>count followed by
count rows (label, score, x1, y1, x2, y2). Errors use ERROR<TAB>message.
Send QUIT to stop. Paddle diagnostics are redirected to stderr.
"""
from __future__ import annotations
import argparse
import contextlib
import json
import os
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any


## @brief parse_args Parses model and worker settings supplied by the C++ parent.
## @return An argparse namespace containing model, device, threshold, merge, and cache values.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--merge-bboxes", choices=("small", "large", "union"), required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    return parser.parse_args()


## @brief as_mapping Converts PaddleOCR result wrappers into mapping objects.
## @param value Mapping, result wrapper, or JSON representation returned by PaddleOCR.
## @return A mapping containing the prediction result.
## @throws TypeError If the result cannot be converted to a mapping.
def as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        mapped = to_dict()
        if isinstance(mapped, Mapping):
            return mapped
    result = getattr(value, "json", None)
    if callable(result):
        result = result()
    if isinstance(result, str):
        result = json.loads(result)
    if isinstance(result, Mapping):
        return result
    raise TypeError(f"Unsupported layout result type: {type(value).__name__}")


## @brief extract_regions Extracts labels, confidence scores, and boxes from model output.
## @param payload PaddleOCR prediction result mapping.
## @return A list of (label, score, [x1, y1, x2, y2]) tuples.
## @details Checks the LayoutDetection result fields first, then compatible layout fields
##          used by other PaddleOCR result wrappers.
def extract_regions(payload: Mapping[str, Any]) -> list[tuple[str, float, list[float]]]:
    if isinstance(payload.get("res"), Mapping):
        payload = payload["res"]
    layout = payload.get("layout_det_res") or payload.get("layout_detection")
    boxes = layout.get("boxes", []) if isinstance(layout, Mapping) else []
    if not boxes:
        for key in ("boxes", "parsing_res_list", "layout_res"):
            boxes = payload.get(key, [])
            if boxes:
                break
    regions = []
    for item in boxes:
        if not isinstance(item, Mapping):
            continue
        bbox = item.get("coordinate") or item.get("bbox") or item.get("block_bbox")
        label = (item.get("label") or item.get("block_label") or item.get("type")
                 or item.get("category"))
        if bbox is None or label is None or len(bbox) != 4:
            continue
        regions.append((str(label), float(item.get("score", item.get("confidence", 0.0))),
                        [float(value) for value in bbox]))
    return regions


## @brief clean_field Removes line and tab characters from a protocol field.
## @param value Text field to sanitize before writing to stdout.
## @return The sanitized single-line field value.
def clean_field(value: str) -> str:
    return value.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def main() -> int:
    args = parse_args()
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(args.model_cache.expanduser().resolve()))
    protocol_out = sys.stdout
    try:
        # Set the cache before importing PaddleOCR, then keep one model instance
        # alive for the full request loop to avoid per-iteration initialization.
        with contextlib.redirect_stdout(sys.stderr):
            from paddleocr import LayoutDetection
            detector = LayoutDetection(
                model_name=args.model, device=args.device, threshold=args.threshold,
                layout_merge_bboxes_mode=args.merge_bboxes)
    except Exception as error:
        protocol_out.write("STARTUP_ERROR\t" + clean_field(str(error)) + "\n")
        protocol_out.flush()
        traceback.print_exc(file=sys.stderr)
        return 1
    protocol_out.write("READY\n")
    protocol_out.flush()
    # Each input line is one image path. Paddle logs go to stderr so stdout stays
    # a deterministic response channel for the C++ pipe reader.
    for line in sys.stdin:
        image_path = line.rstrip("\r\n")
        if image_path == "QUIT":
            break
        try:
            with contextlib.redirect_stdout(sys.stderr):
                predictions = detector.predict(input=image_path)
                regions = extract_regions(as_mapping(predictions[0])) if predictions else []
            if not predictions:
                protocol_out.write("NO_RESULT\n")
            else:
                protocol_out.write(f"OK\t{len(regions)}\n")
            for label, score, bbox in regions:
                protocol_out.write("\t".join((clean_field(label), repr(score),
                    *(repr(value) for value in bbox))) + "\n")
        except Exception as error:
            protocol_out.write("ERROR\t" + clean_field(str(error)) + "\n")
            traceback.print_exc(file=sys.stderr)
        protocol_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
