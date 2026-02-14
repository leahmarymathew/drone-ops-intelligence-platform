from __future__ import annotations
import pytest
import numpy as np
from unittest.mock import MagicMock, patch, AsyncMock
from detection.utils import (
    BoundingBox, DetectionResult, non_max_suppression,
    filter_by_confidence, compute_anomaly_density,
)


def make_box(x1=10, y1=10, x2=100, y2=100, conf=0.9, cls=0, label="crack") -> BoundingBox:
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, class_id=cls, class_label=label)


class TestBoundingBox:
    def test_area(self):
        box = make_box(0, 0, 100, 50)
        assert box.area == 5000.0

    def test_center(self):
        box = make_box(0, 0, 100, 100)
        assert box.center == (50.0, 50.0)

    def test_iou_identical(self):
        box = make_box(0, 0, 100, 100)
        assert box.iou(box) == pytest.approx(1.0)

    def test_iou_no_overlap(self):
        b1 = make_box(0, 0, 50, 50)
        b2 = make_box(60, 60, 110, 110)
        assert b1.iou(b2) == pytest.approx(0.0)

    def test_iou_partial_overlap(self):
        b1 = make_box(0, 0, 100, 100)
        b2 = make_box(50, 50, 150, 150)
        assert 0 < b1.iou(b2) < 1

    def test_to_dict(self):
        box = make_box()
        d = box.to_dict()
        assert "x1" in d and "confidence" in d and "class_label" in d


class TestNMS:
    def test_removes_duplicate(self):
        boxes = [make_box(conf=0.9), make_box(x1=12, y1=12, x2=102, y2=102, conf=0.7)]
        result = non_max_suppression(boxes, iou_threshold=0.45)
        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_keeps_non_overlapping(self):
        b1 = make_box(0, 0, 50, 50, conf=0.9)
        b2 = make_box(100, 100, 150, 150, conf=0.8)
        result = non_max_suppression([b1, b2])
        assert len(result) == 2

    def test_empty_input(self):
        assert non_max_suppression([]) == []


class TestConfidenceFilter:
    def test_filters_below_threshold(self):
        boxes = [make_box(conf=0.9), make_box(conf=0.1), make_box(conf=0.5)]
        result = filter_by_confidence(boxes, threshold=0.5)
        assert len(result) == 2

    def test_keeps_all_above_threshold(self):
        boxes = [make_box(conf=0.8), make_box(conf=0.9)]
        result = filter_by_confidence(boxes, threshold=0.25)
        assert len(result) == 2


class TestDetectionResult:
    def test_high_confidence_boxes(self):
        boxes = [make_box(conf=0.9), make_box(conf=0.5), make_box(conf=0.8)]
        result = DetectionResult(image_path="test.jpg", boxes=boxes)
        assert len(result.high_confidence_boxes) == 2

    def test_anomaly_classes(self):
        boxes = [make_box(label="crack"), make_box(label="corrosion"), make_box(label="crack")]
        result = DetectionResult(image_path="test.jpg", boxes=boxes)
        assert set(result.anomaly_classes) == {"crack", "corrosion"}

    def test_anomaly_density(self):
        boxes = [make_box(0, 0, 100, 100)]
        density = compute_anomaly_density(boxes, image_area=640 * 640)
        assert density == pytest.approx(10000 / (640 * 640))


@pytest.mark.asyncio
async def test_detect_batch_structure():
    with patch("detection.model.DroneDefectDetector.load_model"):
        from detection.model import DroneDefectDetector
        detector = DroneDefectDetector("fake.pt")
        detector._loaded = True
        detector.model = MagicMock()
        mock_result = MagicMock()
        mock_result.boxes = []
        detector.model.return_value = [mock_result]

        with patch("cv2.imread") as mock_read:
            mock_read.return_value = np.zeros((640, 640, 3), dtype=np.uint8)
            with patch("cv2.cvtColor") as mock_cvt:
                mock_cvt.return_value = np.zeros((640, 640, 3), dtype=np.uint8)
                results = await detector.detect_batch(["a.jpg", "b.jpg"])
                assert isinstance(results, list)
