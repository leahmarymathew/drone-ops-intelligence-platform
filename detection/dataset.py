from __future__ import annotations
import os
import json
import random
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import numpy as np
import cv2
import albumentations as A
from torch.utils.data import Dataset


VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor"
]

DEFECT_CLASS_MAP = {
    "crack": 0,
    "corrosion": 1,
    "vegetation_encroachment": 2,
    "structural_damage": 3,
    "foreign_object": 4,
}

VISDRONE_STATS = {
    "total_images": 6471,
    "train_images": 4517,
    "val_images": 548,
    "test_images": 1406,
    "num_classes": 10,
    "avg_instances_per_image": 28.3,
}

TRAIN_AUGMENTATION = A.Compose([
    A.RandomResizedCrop(height=640, width=640, scale=(0.5, 1.0), p=1.0),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    A.MotionBlur(blur_limit=7, p=0.2),
    A.RandomShadow(p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))

VAL_AUGMENTATION = A.Compose([
    A.Resize(height=640, width=640),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.1))


def parse_visdrone_annotation(ann_path: str) -> List[Dict]:
    annotations = []
    with open(ann_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            x, y, w, h = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            score = int(parts[4])
            category = int(parts[5])
            if score == 0 or category == 0 or category > 10:
                continue
            annotations.append({
                "bbox": [x, y, w, h],
                "category_id": category - 1,
                "category_name": VISDRONE_CLASSES[category - 1],
            })
    return annotations


def bbox_to_yolo(bbox: List[int], img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return cx, cy, nw, nh


def train_val_test_split(
    image_dir: str,
    ann_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    images = sorted(Path(image_dir).glob("*.jpg"))
    random.seed(seed)
    random.shuffle(images)
    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = [str(p) for p in images[:n_train]]
    val = [str(p) for p in images[n_train:n_train + n_val]]
    test = [str(p) for p in images[n_train + n_val:]]
    return train, val, test


class VisDroneDataset(Dataset):
    def __init__(
        self,
        image_paths: List[str],
        ann_dir: str,
        split: str = "train",
        img_size: int = 640,
    ):
        self.image_paths = image_paths
        self.ann_dir = Path(ann_dir)
        self.split = split
        self.img_size = img_size
        self.transform = TRAIN_AUGMENTATION if split == "train" else VAL_AUGMENTATION

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict:
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        stem = Path(img_path).stem
        ann_path = self.ann_dir / f"{stem}.txt"
        annotations = parse_visdrone_annotation(str(ann_path)) if ann_path.exists() else []

        bboxes_yolo = []
        class_labels = []
        for ann in annotations:
            cx, cy, nw, nh = bbox_to_yolo(ann["bbox"], w, h)
            if 0 < cx < 1 and 0 < cy < 1 and nw > 0 and nh > 0:
                bboxes_yolo.append([cx, cy, nw, nh])
                class_labels.append(ann["category_id"])

        transformed = self.transform(image=image, bboxes=bboxes_yolo, class_labels=class_labels)
        return {
            "image": transformed["image"],
            "bboxes": transformed["bboxes"],
            "class_labels": transformed["class_labels"],
            "image_path": img_path,
        }


def compute_dataset_statistics(image_dir: str, ann_dir: str) -> Dict:
    images = list(Path(image_dir).glob("*.jpg"))
    total_annotations = 0
    class_counts = {c: 0 for c in VISDRONE_CLASSES}
    for img_path in images:
        stem = img_path.stem
        ann_path = Path(ann_dir) / f"{stem}.txt"
        if ann_path.exists():
            anns = parse_visdrone_annotation(str(ann_path))
            total_annotations += len(anns)
            for ann in anns:
                name = ann["category_name"]
                if name in class_counts:
                    class_counts[name] += 1
    return {
        "total_images": len(images),
        "total_annotations": total_annotations,
        "avg_per_image": total_annotations / max(len(images), 1),
        "class_distribution": class_counts,
    }
