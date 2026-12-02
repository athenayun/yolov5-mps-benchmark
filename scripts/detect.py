
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_DIR = PROJECT_ROOT / "yolov5"


def resolve_path(path):
    return (PROJECT_ROOT / path).resolve()


def resolve_source(source):
    """Resolve local inputs while preserving webcams and URLs."""

    if source.isnumeric():
        return source

    if source.lower().startswith(
        ("http://", "https://", "rtsp://", "rtmp://")
    ):
        return source

    return str(resolve_path(source))


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with a trained YOLOv5 model."
    )

    parser.add_argument(
        "--weights",
        required=True,
        help="Path to model checkpoint",
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Image, video, directory, webcam or URL",
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--iou-thres",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--device",
        default="mps",
    )

    parser.add_argument(
        "--output",
        default="outputs/inference",
    )

    parser.add_argument(
        "--name",
        default="predict",
    )

    parser.add_argument(
        "--save-txt",
        action="store_true",
    )

    parser.add_argument(
        "--save-conf",
        action="store_true",
    )

    parser.add_argument(
        "--view-img",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    weights = resolve_path(args.weights)

    if not weights.is_file():
        raise FileNotFoundError(weights)

    if not (YOLO_DIR / "detect.py").is_file():
        raise FileNotFoundError(
            "Run scripts/setup.sh first."
        )

    if not 0 <= args.conf_thres <= 1:
        raise ValueError("Invalid confidence threshold.")

    if not 0 <= args.iou_thres <= 1:
        raise ValueError("Invalid IoU threshold.")

    source = resolve_source(args.source)

    command = [
        sys.executable,
        str(YOLO_DIR / "detect.py"),
        "--weights", str(weights),
        "--source", source,
        "--imgsz", str(args.image_size),
        "--conf-thres", str(args.conf_thres),
        "--iou-thres", str(args.iou_thres),
        "--device", args.device,
        "--project", str(resolve_path(args.output)),
        "--name", args.name,
    ]

    if args.save_txt or args.save_conf:
        command.append("--save-txt")

    if args.save_conf:
        command.append("--save-conf")

    if args.view_img:
        command.append("--view-img")

    env = os.environ.copy()

    if args.device == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    print("=== YOLOv5 Inference ===")
    print(f"Weights: {weights}")
    print(f"Source: {source}")
    print(shlex.join(command), flush=True)

    if args.dry_run:
        print("Dry run completed.")
        return

    subprocess.run(
        command,
        cwd=YOLO_DIR,
        env=env,
        check=True,
    )

    print("\nInference completed.")


if __name__ == "__main__":
    main()
