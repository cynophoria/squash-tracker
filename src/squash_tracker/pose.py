from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PlayerPose:
    bbox: tuple[int, int, int, int]
    score: float
    keypoints_xy: np.ndarray
    keypoints_conf: np.ndarray


class PoseEstimator:
    def __init__(
        self,
        model_name: str = "yolov8n-pose.pt",
        conf: float = 0.35,
        imgsz: int = 960,
        device: Optional[str] = None,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def predict(self, frame: np.ndarray) -> list[PlayerPose]:
        results = self.model.predict(
            frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        if result.boxes is None or result.keypoints is None:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        kxy = result.keypoints.xy.cpu().numpy()
        kconf = result.keypoints.conf
        if kconf is None:
            kconf_np = np.ones(kxy.shape[:2], dtype=np.float32)
        else:
            kconf_np = kconf.cpu().numpy()

        poses: list[PlayerPose] = []
        for box, score, xy, conf in zip(boxes, scores, kxy, kconf_np):
            x1, y1, x2, y2 = box.astype(int).tolist()
            poses.append(
                PlayerPose(
                    bbox=(x1, y1, x2, y2),
                    score=float(score),
                    keypoints_xy=xy,
                    keypoints_conf=conf,
                )
            )
        return poses
