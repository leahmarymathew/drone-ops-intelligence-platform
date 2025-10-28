from __future__ import annotations
import os
import yaml
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class TrainConfig:
    data_yaml: str = "data/visdrone.yaml"
    weights: str = "yolov8n.pt"
    epochs: int = 100
    batch_size: int = 16
    img_size: int = 640
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: int = 3
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    box_loss_gain: float = 7.5
    cls_loss_gain: float = 0.5
    dfl_loss_gain: float = 1.5
    mosaic: float = 1.0
    mixup: float = 0.1
    copy_paste: float = 0.1
    degrees: float = 10.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 2.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    project: str = "runs/train"
    name: str = "drone_defect_v1"
    device: str = "0"
    workers: int = 8
    patience: int = 50
    save_period: int = 10
    val: bool = True
    plots: bool = True


def build_data_yaml(
    train_dir: str,
    val_dir: str,
    test_dir: str,
    output_path: str = "data/visdrone.yaml",
) -> str:
    data = {
        "path": str(Path(train_dir).parent.parent),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 5,
        "names": ["crack", "corrosion", "vegetation_encroachment", "structural_damage", "foreign_object"],
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)
    return output_path


def train(config: TrainConfig) -> dict:
    from ultralytics import YOLO
    model = YOLO(config.weights)
    results = model.train(
        data=config.data_yaml,
        epochs=config.epochs,
        batch=config.batch_size,
        imgsz=config.img_size,
        lr0=config.lr0,
        lrf=config.lrf,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
        warmup_epochs=config.warmup_epochs,
        warmup_momentum=config.warmup_momentum,
        warmup_bias_lr=config.warmup_bias_lr,
        box=config.box_loss_gain,
        cls=config.cls_loss_gain,
        dfl=config.dfl_loss_gain,
        mosaic=config.mosaic,
        mixup=config.mixup,
        copy_paste=config.copy_paste,
        degrees=config.degrees,
        translate=config.translate,
        scale=config.scale,
        shear=config.shear,
        perspective=config.perspective,
        flipud=config.flipud,
        fliplr=config.fliplr,
        project=config.project,
        name=config.name,
        device=config.device,
        workers=config.workers,
        patience=config.patience,
        save_period=config.save_period,
        val=config.val,
        plots=config.plots,
        exist_ok=True,
    )
    metrics = {
        "map50": float(results.results_dict.get("metrics/mAP50(B)", 0)),
        "map50_95": float(results.results_dict.get("metrics/mAP50-95(B)", 0)),
        "precision": float(results.results_dict.get("metrics/precision(B)", 0)),
        "recall": float(results.results_dict.get("metrics/recall(B)", 0)),
    }
    return metrics


def evaluate(weights_path: str, data_yaml: str, img_size: int = 640, device: str = "0") -> dict:
    from ultralytics import YOLO
    model = YOLO(weights_path)
    results = model.val(data=data_yaml, imgsz=img_size, device=device, verbose=True)
    return {
        "map50": float(results.results_dict.get("metrics/mAP50(B)", 0)),
        "map50_95": float(results.results_dict.get("metrics/mAP50-95(B)", 0)),
        "precision": float(results.results_dict.get("metrics/precision(B)", 0)),
        "recall": float(results.results_dict.get("metrics/recall(B)", 0)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/visdrone.yaml")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="drone_defect_v1")
    args = parser.parse_args()

    cfg = TrainConfig(
        data_yaml=args.data,
        weights=args.weights,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.img_size,
        device=args.device,
        name=args.name,
    )
    metrics = train(cfg)
    print(f"Training complete. mAP@0.5: {metrics['map50']:.4f}")
