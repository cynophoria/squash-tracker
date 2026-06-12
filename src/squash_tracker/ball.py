from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class BallDetection:
    x: float
    y: float
    radius: float
    confidence: float
    source: str

    @property
    def center(self) -> tuple[int, int]:
        return int(round(self.x)), int(round(self.y))


class BallTracker:
    def __init__(
        self,
        min_area: float = 3.0,
        max_area: float = 180.0,
        min_radius: float = 1.5,
        max_radius: float = 10.0,
        player_mask_pad: int = 32,
        max_track_jump: float = 120.0,
        roi: Optional[tuple[int, int, int, int]] = None,
        hsv_range: Optional[tuple[int, int, int, int, int, int]] = None,
        yolo_model: Optional[str] = None,
        yolo_conf: float = 0.20,
        device: Optional[str] = None,
    ) -> None:
        self.min_area = min_area
        self.max_area = max_area
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.player_mask_pad = player_mask_pad
        self.max_track_jump = max_track_jump
        self.roi = roi
        self.hsv_range = hsv_range
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=250,
            varThreshold=18,
            detectShadows=False,
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kalman = self._make_kalman()
        self.has_state = False
        self.last_detection: Optional[BallDetection] = None
        self.yolo_conf = yolo_conf
        self.device = device
        self.yolo = None
        if yolo_model:
            from ultralytics import YOLO

            self.yolo = YOLO(yolo_model)

    def update(
        self,
        frame: np.ndarray,
        player_boxes: list[tuple[int, int, int, int]],
    ) -> tuple[Optional[BallDetection], Optional[BallDetection]]:
        prediction = self._predict()
        candidates = self._detect_with_yolo(frame)
        candidates.extend(self._detect_by_motion(frame, player_boxes, prediction))

        detection = self._choose_candidate(candidates, prediction)
        if detection is not None:
            self._correct(detection)
            self.last_detection = detection
            tracked = detection
        else:
            tracked = prediction

        return detection, tracked

    def _make_kalman(self) -> cv2.KalmanFilter:
        kalman = cv2.KalmanFilter(4, 2)
        kalman.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        kalman.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            dtype=np.float32,
        )
        kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.05
        kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        kalman.errorCovPost = np.eye(4, dtype=np.float32)
        return kalman

    def _predict(self) -> Optional[BallDetection]:
        if not self.has_state:
            return None
        state = self.kalman.predict()
        radius = self.last_detection.radius if self.last_detection else 4.0
        return BallDetection(float(state[0]), float(state[1]), radius, 0.0, "kalman")

    def _correct(self, detection: BallDetection) -> None:
        measurement = np.array([[np.float32(detection.x)], [np.float32(detection.y)]])
        if not self.has_state:
            self.kalman.statePost = np.array(
                [[detection.x], [detection.y], [0.0], [0.0]],
                dtype=np.float32,
            )
            self.has_state = True
        self.kalman.correct(measurement)

    def _detect_with_yolo(self, frame: np.ndarray) -> list[BallDetection]:
        if self.yolo is None:
            return []
        results = self.yolo.predict(
            frame,
            conf=self.yolo_conf,
            device=self.device,
            verbose=False,
        )
        detections: list[BallDetection] = []
        if not results or results[0].boxes is None:
            return detections
        boxes = results[0].boxes.xyxy.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box
            w = x2 - x1
            h = y2 - y1
            area = w * h
            radius = float(max(w, h) / 2)
            if self.min_area <= area <= self.max_area * 3 and self.min_radius <= radius <= self.max_radius * 1.8:
                detections.append(
                    BallDetection(
                        x=float((x1 + x2) / 2),
                        y=float((y1 + y2) / 2),
                        radius=radius,
                        confidence=float(score),
                        source="yolo",
                    )
                )
        return detections

    def _detect_by_motion(
        self,
        frame: np.ndarray,
        player_boxes: list[tuple[int, int, int, int]],
        prediction: Optional[BallDetection],
    ) -> list[BallDetection]:
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        fg = self.bg.apply(blur)
        _, fg = cv2.threshold(fg, 180, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel, iterations=1)
        fg = cv2.dilate(fg, self.kernel, iterations=1)

        self._apply_roi_mask(fg)
        self._apply_player_mask(fg, player_boxes)

        if self.hsv_range is not None:
            color_mask = self._hsv_mask(frame)
            fg = cv2.bitwise_and(fg, color_mask)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[BallDetection] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not self.min_area <= area <= self.max_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            aspect = max(w / max(h, 1), h / max(w, 1))
            if aspect > 1.8:
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            if circularity < 0.35:
                continue

            (x, y), radius = cv2.minEnclosingCircle(contour)
            if radius < self.min_radius or radius > self.max_radius:
                continue

            if self._inside_player(x, y, player_boxes):
                continue

            confidence = min(0.95, 0.25 + circularity * 0.45 + min(area / self.max_area, 1.0) * 0.30)
            if prediction is not None:
                distance = np.hypot(x - prediction.x, y - prediction.y)
                confidence += max(0.0, 0.25 - distance / 400.0)

            detections.append(
                BallDetection(
                    x=float(x),
                    y=float(y),
                    radius=float(radius),
                    confidence=float(min(confidence, 0.99)),
                    source="motion",
                )
            )
        return detections

    def _hsv_mask(self, frame: np.ndarray) -> np.ndarray:
        hmin, hmax, smin, smax, vmin, vmax = self.hsv_range or (0, 180, 0, 255, 0, 255)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([hmin, smin, vmin], dtype=np.uint8)
        upper = np.array([hmax, smax, vmax], dtype=np.uint8)
        if hmin <= hmax:
            mask = cv2.inRange(hsv, lower, upper)
        else:
            lower_a = np.array([0, smin, vmin], dtype=np.uint8)
            upper_a = np.array([hmax, smax, vmax], dtype=np.uint8)
            lower_b = np.array([hmin, smin, vmin], dtype=np.uint8)
            upper_b = np.array([180, smax, vmax], dtype=np.uint8)
            mask = cv2.bitwise_or(cv2.inRange(hsv, lower_a, upper_a), cv2.inRange(hsv, lower_b, upper_b))
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)

    def _apply_roi_mask(self, mask: np.ndarray) -> None:
        if self.roi is None:
            return
        height, width = mask.shape[:2]
        x1, y1, x2, y2 = self.roi
        x1 = max(0, min(width, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height, y1))
        y2 = max(0, min(height, y2))
        keep = np.zeros_like(mask)
        keep[y1:y2, x1:x2] = 255
        cv2.bitwise_and(mask, keep, dst=mask)

    def _apply_player_mask(self, mask: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> None:
        height, width = mask.shape[:2]
        pad = self.player_mask_pad
        for x1, y1, x2, y2 in boxes:
            xa = max(0, x1 - pad)
            ya = max(0, y1 - pad)
            xb = min(width, x2 + pad)
            yb = min(height, y2 + pad)
            mask[ya:yb, xa:xb] = 0

    def _inside_player(self, x: float, y: float, boxes: list[tuple[int, int, int, int]]) -> bool:
        for x1, y1, x2, y2 in boxes:
            pad = self.player_mask_pad
            if x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad:
                return True
        return False

    def _choose_candidate(
        self,
        candidates: list[BallDetection],
        prediction: Optional[BallDetection],
    ) -> Optional[BallDetection]:
        if not candidates:
            return None
        if prediction is None:
            return max(candidates, key=lambda item: item.confidence)

        def score(candidate: BallDetection) -> float:
            distance = np.hypot(candidate.x - prediction.x, candidate.y - prediction.y)
            if distance > self.max_track_jump and candidate.source != "yolo":
                return -1.0
            return candidate.confidence - min(distance / 300.0, 0.9)

        best = max(candidates, key=score)
        return best if score(best) >= 0.0 else None
