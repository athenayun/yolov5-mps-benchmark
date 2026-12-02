
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_DIR = PROJECT_ROOT / "yolov5"


def resolve_path(path):
    return (PROJECT_ROOT / path).resolve()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained YOLOv5 model."
    )

    parser.add_argument(
        "--weights",
        required=True,
        help="Path to trained model checkpoint",
    )

    parser.add_argument(
        "--dataset-config",
        required=True,
        help="Dataset configuration YAML",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--device",
        default="mps",
    )

    parser.add_argument(
        "--output",
        default="outputs/evaluation",
    )

    parser.add_argument(
        "--name",
        default="eval",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    weights = resolve_path(args.weights)

    if not weights.is_file():
        raise FileNotFoundError(weights)

    if not (YOLO_DIR / "val.py").is_file():
        raise FileNotFoundError(
            "Run scripts/setup.sh first."
        )

    config_path = resolve_path(args.dataset_config)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dataset_dir = resolve_path(
        config["paths"]["root"]
    )

    data_yaml = dataset_dir / "data.yaml"

    if not data_yaml.is_file():
        raise FileNotFoundError(
            "Run download_dataset.py first."
        )

    if not config["paths"].get(args.split):
        raise ValueError(
            f"Dataset does not define split: {args.split}"
        )

    command = [
        sys.executable,
        str(YOLO_DIR / "val.py"),
        "--weights", str(weights),
        "--data", str(data_yaml),
        "--task", args.split,
        "--imgsz", str(args.image_size),
        "--batch-size", str(args.batch_size),
        "--workers", str(args.workers),
        "--device", args.device,
        "--project", str(resolve_path(args.output)),
        "--name", args.name,
        "--verbose",
    ]

    env = os.environ.copy()

    if args.device == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    print("=== YOLOv5 Evaluation ===")
    print(f"Weights: {weights}")
    print(f"Dataset: {config['dataset_id']}")
    print(f"Split: {args.split}")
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

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
