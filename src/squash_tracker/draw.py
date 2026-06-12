from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .ball import BallDetection
from .pose import PlayerPose


COCO_EDGES = [
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
]


class Annotator:
    def __init__(self, trail_length: int = 60, render_mode: str = "overlay") -> None:
        self.trail: deque[tuple[int, int]] = deque(maxlen=trail_length)
        self.render_mode = render_mode

    def draw(
        self,
        frame: np.ndarray,
        poses: list[PlayerPose],
        detection: BallDetection | None,
        tracked: BallDetection | None,
        frame_index: int,
    ) -> np.ndarray:
        if self.render_mode == "skeleton":
            out = np.zeros_like(frame)
        else:
            out = frame.copy()
        for pose in poses:
            self._draw_pose(out, pose)
        if self.render_mode != "skeleton":
            self._draw_ball(out, detection, tracked)
            cv2.putText(
                out,
                f"frame {frame_index}",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return out

    def _draw_pose(self, frame: np.ndarray, pose: PlayerPose) -> None:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = pose.bbox
        if self.render_mode != "skeleton":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 255), 2)
            cv2.putText(
                frame,
                f"player {pose.score:.2f}",
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (40, 220, 255),
                2,
                cv2.LINE_AA,
            )

        for a, b in COCO_EDGES:
            if a >= len(pose.keypoints_xy) or b >= len(pose.keypoints_xy):
                continue
            if not self._valid_keypoint(pose.keypoints_xy[a], pose.keypoints_conf[a], width, height):
                continue
            if not self._valid_keypoint(pose.keypoints_xy[b], pose.keypoints_conf[b], width, height):
                continue
            pa = tuple(pose.keypoints_xy[a].astype(int))
            pb = tuple(pose.keypoints_xy[b].astype(int))
            cv2.line(frame, pa, pb, (40, 255, 120), 2, cv2.LINE_AA)

        for point, conf in zip(pose.keypoints_xy, pose.keypoints_conf):
            if not self._valid_keypoint(point, conf, width, height):
                continue
            cv2.circle(frame, tuple(point.astype(int)), 3, (255, 80, 80), -1, cv2.LINE_AA)

    def _valid_keypoint(self, point: np.ndarray, conf: float, width: int, height: int) -> bool:
        if conf < 0.25:
            return False
        x, y = float(point[0]), float(point[1])
        if not np.isfinite(x) or not np.isfinite(y):
            return False
        if x <= 1.0 and y <= 1.0:
            return False
        return 0.0 <= x < width and 0.0 <= y < height

    def _draw_ball(
        self,
        frame: np.ndarray,
        detection: BallDetection | None,
        tracked: BallDetection | None,
    ) -> None:
        if tracked is not None:
            self.trail.append(tracked.center)

        if len(self.trail) > 1:
            points = list(self.trail)
            for idx in range(1, len(points)):
                alpha = idx / len(points)
                color = (0, int(120 + 120 * alpha), 255)
                cv2.line(frame, points[idx - 1], points[idx], color, 2, cv2.LINE_AA)

        if tracked is None:
            return

        color = (0, 255, 255) if detection is not None else (180, 180, 180)
        label = f"ball {tracked.source}"
        cv2.circle(frame, tracked.center, max(4, int(round(tracked.radius))), color, 2, cv2.LINE_AA)
        cv2.circle(frame, tracked.center, 2, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            label,
            (tracked.center[0] + 8, tracked.center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
