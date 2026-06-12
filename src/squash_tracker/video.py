from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import cv2

from .draw import Annotator
from .pose import PoseEstimator


def analyze_video(
    input_path: Path,
    output_path: Path,
    pose: PoseEstimator,
    ball: object | None = None,
    csv_path: Optional[Path] = None,
    trail: int = 60,
    show: bool = False,
    show_result: bool = False,
    render_mode: str = "overlay",
) -> None:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    csv_file = None
    csv_writer = None
    if csv_path is not None and ball is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "time_sec", "x", "y", "radius", "confidence", "detected", "source"])
    elif csv_path is not None:
        print("ball tracking is disabled; CSV output was skipped")

    annotator = Annotator(trail_length=trail, render_mode=render_mode)
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            poses = pose.predict(frame)
            detection = None
            tracked = None
            if ball is not None:
                player_boxes = [item.bbox for item in poses]
                detection, tracked = ball.update(frame, player_boxes)
            annotated = annotator.draw(frame, poses, detection, tracked, frame_index)
            writer.write(annotated)

            if csv_writer is not None:
                if tracked is None:
                    csv_writer.writerow([frame_index, frame_index / fps, "", "", "", "", 0, ""])
                else:
                    csv_writer.writerow(
                        [
                            frame_index,
                            f"{frame_index / fps:.6f}",
                            f"{tracked.x:.3f}",
                            f"{tracked.y:.3f}",
                            f"{tracked.radius:.3f}",
                            f"{tracked.confidence:.3f}",
                            1 if detection is not None else 0,
                            tracked.source,
                        ]
                    )

            if show:
                cv2.imshow("squash tracker", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1
            if frame_index % 50 == 0:
                suffix = f"/{total}" if total else ""
                print(f"processed {frame_index}{suffix} frames")
    finally:
        cap.release()
        writer.release()
        if csv_file is not None:
            csv_file.close()
        if show:
            cv2.destroyAllWindows()
    if show_result:
        display_video(output_path, "squash tracker result")


def display_video(video_path: Path, window_name: str = "squash tracker result") -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open output video for display: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    delay = max(1, int(1000 / fps))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow(window_name, frame)
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyWindow(window_name)
