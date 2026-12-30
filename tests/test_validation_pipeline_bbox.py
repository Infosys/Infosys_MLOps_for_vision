'''
Copyright 2025-2026 Infosys Ltd.

Tests for reading benchmark boxes back from the analysis data (issue #5).
'''
import os
import sys
import types
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# validation_pipeline imports torch and the YOLO patch inference module; they are not needed here
for name in ("torch", "torchvision", "torchvision.ops", "torchvision.ops.boxes", "module.patch_inference"):
    sys.modules.setdefault(name, MagicMock())

from module.validation_pipeline import IVAValidationPipeline


def _bbox(result, bbox_type):
    pipeline = types.SimpleNamespace(img_path="no_such_folder")
    return IVAValidationPipeline.extract_bbox_from_benchmark(pipeline, result, bbox_type)


def test_bench_columns_hold_corners():
    # inference_images writes yolo_to_pascal_voc corners [x1, y1, x2, y2] into these columns
    result = {"Bench-X": "100", "Bench-Y": "100", "Bench-Width": "150", "Bench-Height": "150"}
    assert _bbox(result, "bench") == [100, 100, 150, 150]


def test_pred_columns_hold_corners():
    result = {"Pred-X": "20", "Pred-Y": "30", "Pred-Width": "60", "Pred-Height": "90"}
    assert _bbox(result, "pred") == [20, 30, 60, 90]
