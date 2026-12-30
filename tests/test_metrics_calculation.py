'''
Copyright 2025-2026 Infosys Ltd.

Tests for analyze_detections IoU matching (issue #4).
'''
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import tempfile

# metrics_calculation lists the ground truth image folder when it is imported
_tmp_dir = tempfile.mkdtemp()
os.makedirs(os.path.join(_tmp_dir, "groundtruth_testing_data", "data", "original images"))
_cwd = os.getcwd()
os.chdir(_tmp_dir)
try:
    from module import metrics_calculation as mc
finally:
    os.chdir(_cwd)


def _box(name, box, image="img1.jpg"):
    return {"image_name": image, "category": "cat", "class_name": name, "bounding_box": box}


def _fixed_iou(values):
    """calculate_iou stub that returns the IoU for each (gt, pred) pair of boxes."""
    def fake(gt_box, pred_box, *args, **kwargs):
        return values[(tuple(gt_box), tuple(pred_box))]
    return fake


def test_low_iou_same_class_is_not_a_correct_detection(monkeypatch):
    gt = [_box("car", [0, 0, 10, 10])]
    pred = [_box("car", [8, 8, 20, 20])]
    monkeypatch.setattr(mc, "calculate_iou", _fixed_iou({((0, 0, 10, 10), (8, 8, 20, 20)): 0.1}))

    correct, mispred, missed = mc.analyze_detections(gt, pred, iou_threshold=0.5)

    assert correct == []
    assert len(missed) == 1


def test_iou_above_threshold_is_a_correct_detection(monkeypatch):
    gt = [_box("car", [0, 0, 10, 10])]
    pred = [_box("car", [1, 1, 10, 10])]
    monkeypatch.setattr(mc, "calculate_iou", _fixed_iou({((0, 0, 10, 10), (1, 1, 10, 10)): 0.8}))

    correct, mispred, missed = mc.analyze_detections(gt, pred, iou_threshold=0.5)

    assert len(correct) == 1
    assert missed == []


def test_one_prediction_matches_only_one_ground_truth(monkeypatch):
    gt = [_box("car", [0, 0, 10, 10]), _box("car", [2, 2, 12, 12])]
    pred = [_box("car", [1, 1, 11, 11])]
    monkeypatch.setattr(mc, "calculate_iou", _fixed_iou({
        ((0, 0, 10, 10), (1, 1, 11, 11)): 0.7,
        ((2, 2, 12, 12), (1, 1, 11, 11)): 0.7,
    }))

    correct, mispred, missed = mc.analyze_detections(gt, pred, iou_threshold=0.5)

    assert len(correct) == 1
    assert len(missed) == 1
