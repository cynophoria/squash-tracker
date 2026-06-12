from __future__ import annotations

import argparse
from pathlib import Path


def parse_hsv(value: str) -> tuple[int, int, int, int, int, int]:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 6:
        raise argparse.ArgumentTypeError("HSV range must be hmin,hmax,smin,smax,vmin,vmax")
    hmin, hmax, smin, smax, vmin, vmax = parts
    if not (0 <= hmin <= 180 and 0 <= hmax <= 180):
        raise argparse.ArgumentTypeError("Hue values must be in 0..180")
    if not all(0 <= item <= 255 for item in (smin, smax, vmin, vmax)):
        raise argparse.ArgumentTypeError("Saturation and value must be in 0..255")
    return hmin, hmax, smin, smax, vmin, vmax


def parse_roi(value: str) -> tuple[int, int, int, int]:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be x1,y1,x2,y2")
    x1, y1, x2, y2 = parts
    if x2 <= x1 or y2 <= y1:
        raise argparse.ArgumentTypeError("ROI must satisfy x2 > x1 and y2 > y1")
    return x1, y1, x2, y2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="squash-analyze",
        description="Detect squash players and draw pose skeletons.",
    )
    parser.add_argument("input", type=Path, help="Input squash video path")
    parser.add_argument("-o", "--output", type=Path, default=Path("output/squash_annotated.mp4"))
    parser.add_argument("--csv", type=Path, help="Optional CSV output for ball tracking data when ball tracking is enabled")
    parser.add_argument("--pose-model", default="yolov8n-pose.pt", help="Ultralytics pose model")
    parser.add_argument(
        "--enable-ball-tracking",
        action="store_true",
        help="Enable experimental squash ball detection and tracking",
    )
    parser.add_argument("--ball-model", help="Optional custom YOLO model for squash ball detection")
    parser.add_argument("--device", help="Ultralytics device, for example cpu, 0, or cuda:0")
    parser.add_argument("--conf", type=float, default=0.35, help="Player pose confidence threshold")
    parser.add_argument("--imgsz", type=int, default=960, help="Pose inference image size")
    parser.add_argument("--ball-hsv", type=parse_hsv, help="HSV range hmin,hmax,smin,smax,vmin,vmax")
    parser.add_argument("--min-ball-area", type=float, default=3.0)
    parser.add_argument("--max-ball-area", type=float, default=180.0)
    parser.add_argument("--min-ball-radius", type=float, default=1.5)
    parser.add_argument("--max-ball-radius", type=float, default=10.0)
    parser.add_argument("--player-mask-pad", type=int, default=32)
    parser.add_argument("--max-track-jump", type=float, default=120.0)
    parser.add_argument("--ball-roi", type=parse_roi, help="Only search ball inside x1,y1,x2,y2")
    parser.add_argument("--ball-conf", type=float, default=0.20, help="Custom ball YOLO confidence")
    parser.add_argument("--trail", type=int, default=60, help="Number of ball trail points to draw")
    parser.add_argument(
        "--render-mode",
        choices=("overlay", "skeleton"),
        default="overlay",
        help="overlay draws on the video; skeleton uses a black background with skeleton only",
    )
    parser.add_argument("--show", action="store_true", help="Preview while processing; press q to stop")
    parser.add_argument("--show-result", action="store_true", help="Play the output video after processing; press q to stop")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    from .pose import PoseEstimator
    from .video import analyze_video

    pose = PoseEstimator(
        model_name=args.pose_model,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )
    ball = None
    if args.enable_ball_tracking:
        from .ball import BallTracker

        ball = BallTracker(
            min_area=args.min_ball_area,
            max_area=args.max_ball_area,
            min_radius=args.min_ball_radius,
            max_radius=args.max_ball_radius,
            player_mask_pad=args.player_mask_pad,
            max_track_jump=args.max_track_jump,
            roi=args.ball_roi,
            hsv_range=args.ball_hsv,
            yolo_model=args.ball_model,
            yolo_conf=args.ball_conf,
            device=args.device,
        )
    analyze_video(
        input_path=args.input,
        output_path=args.output,
        pose=pose,
        ball=ball,
        csv_path=args.csv,
        trail=args.trail,
        show=args.show,
        show_result=args.show_result,
        render_mode=args.render_mode,
    )
    print(f"wrote {args.output}")
    if args.csv and args.enable_ball_tracking:
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
