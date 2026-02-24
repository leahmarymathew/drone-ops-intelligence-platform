from __future__ import annotations
import asyncio
import time
from pathlib import Path
from typing import List, Optional
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor

from .utils import BoundingBox, DetectionResult, non_max_suppression, filter_by_confidence

DEFECT_CLASSES = {
    0: "crack",
    1: "corrosion",
    2: "vegetation_encroachment",
    3: "structural_damage",
    4: "foreign_object",
}

import os
_MAX_WORKERS = int(os.getenv("INFERENCE_WORKERS", "4"))
_executor = ThreadPoolExecutor(max_workers=_MAX_WORKERS)


class DroneDefectDetector:
    def __init__(
        self,
        weights_path: str,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        device: str = "cpu",
    ):
        self.weights_path = weights_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = device
        self.model = None
        self._loaded = False

    def load_model(self, weights_path: Optional[str] = None) -> None:
        from ultralytics import YOLO
        path = weights_path or self.weights_path
        self.model = YOLO(path)
        self.model.to(self.device)
        self._loaded = True

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load_model()

    def _run_inference(self, image: np.ndarray) -> List[BoundingBox]:
        results = self.model(image, verbose=False, conf=self.confidence_threshold)
        boxes: List[BoundingBox] = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                label = DEFECT_CLASSES.get(cls_id, f"class_{cls_id}")
                boxes.append(BoundingBox(
                    x1=float(xyxy[0]), y1=float(xyxy[1]),
                    x2=float(xyxy[2]), y2=float(xyxy[3]),
                    confidence=conf,
                    class_id=cls_id,
                    class_label=label,
                ))
        filtered = filter_by_confidence(boxes, self.confidence_threshold)
        return non_max_suppression(filtered, self.nms_threshold)

    def detect_single(self, image_path: str) -> DetectionResult:
        self._ensure_loaded()
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        t0 = time.perf_counter()
        boxes = self._run_inference(image_rgb)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return DetectionResult(
            image_path=image_path,
            boxes=boxes,
            inference_time_ms=elapsed_ms,
            image_width=w,
            image_height=h,
        )

    async def detect_batch(
        self,
        image_paths: List[str],
        batch_size: int = 8,
        max_concurrent_batches: int = 2,
    ) -> List[DetectionResult]:
        self._ensure_loaded()
        loop = asyncio.get_event_loop()
        results: List[DetectionResult] = []

        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i + batch_size]
            images = []
            valid_paths = []
            dims = []
            for p in batch:
                img = cv2.imread(p)
                if img is None:
                    continue
                h, w = img.shape[:2]
                dims.append((w, h))
                images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                valid_paths.append(p)

            if not images:
                continue

            t0 = time.perf_counter()
            raw_results = await loop.run_in_executor(
                _executor,
                lambda imgs=images: self.model(imgs, verbose=False, conf=self.confidence_threshold),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            per_image_ms = elapsed_ms / max(len(images), 1)

            for idx, r in enumerate(raw_results):
                boxes: List[BoundingBox] = []
                if r.boxes is not None:
                    for box in r.boxes:
                        xyxy = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())
                        label = DEFECT_CLASSES.get(cls_id, f"class_{cls_id}")
                        boxes.append(BoundingBox(
                            x1=float(xyxy[0]), y1=float(xyxy[1]),
                            x2=float(xyxy[2]), y2=float(xyxy[3]),
                            confidence=conf,
                            class_id=cls_id,
                            class_label=label,
                        ))
                filtered = filter_by_confidence(boxes, self.confidence_threshold)
                nms_boxes = non_max_suppression(filtered, self.nms_threshold)
                w, h = dims[idx]
                results.append(DetectionResult(
                    image_path=valid_paths[idx],
                    boxes=nms_boxes,
                    inference_time_ms=per_image_ms,
                    image_width=w,
                    image_height=h,
                ))

        return results

    def warmup(self, img_size: int = 640) -> None:
        self._ensure_loaded()
        dummy = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        self._run_inference(dummy)
