from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_label: str

    @property
    def area(self) -> float:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def iou(self, other: "BoundingBox") -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "x1": self.x1, "y1": self.y1,
            "x2": self.x2, "y2": self.y2,
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_label": self.class_label,
        }


@dataclass
class DetectionResult:
    image_path: str
    boxes: List[BoundingBox] = field(default_factory=list)
    inference_time_ms: float = 0.0
    image_width: int = 0
    image_height: int = 0

    @property
    def high_confidence_boxes(self) -> List[BoundingBox]:
        return [b for b in self.boxes if b.confidence >= 0.75]

    @property
    def anomaly_classes(self) -> List[str]:
        return list({b.class_label for b in self.boxes})

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "boxes": [b.to_dict() for b in self.boxes],
            "inference_time_ms": self.inference_time_ms,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "detection_count": len(self.boxes),
        }


def non_max_suppression(boxes: List[BoundingBox], iou_threshold: float = 0.45) -> List[BoundingBox]:
    if not boxes:
        return []
    boxes_sorted = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    kept: List[BoundingBox] = []
    for candidate in boxes_sorted:
        if all(candidate.iou(k) < iou_threshold for k in kept):
            kept.append(candidate)
    return kept


def filter_by_confidence(boxes: List[BoundingBox], threshold: float = 0.25) -> List[BoundingBox]:
    return [b for b in boxes if b.confidence >= threshold]


def xyxy_to_xywh(box: BoundingBox) -> Tuple[float, float, float, float]:
    w = box.x2 - box.x1
    h = box.y2 - box.y1
    return box.x1, box.y1, w, h


def scale_boxes(boxes: List[BoundingBox], scale_x: float, scale_y: float) -> List[BoundingBox]:
    scaled = []
    for b in boxes:
        scaled.append(BoundingBox(
            x1=b.x1 * scale_x, y1=b.y1 * scale_y,
            x2=b.x2 * scale_x, y2=b.y2 * scale_y,
            confidence=b.confidence,
            class_id=b.class_id,
            class_label=b.class_label,
        ))
    return scaled


def compute_anomaly_density(boxes: List[BoundingBox], image_area: float) -> float:
    if image_area <= 0:
        return 0.0
    total_defect_area = sum(b.area for b in boxes)
    return total_defect_area / image_area
