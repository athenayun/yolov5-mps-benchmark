
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_DIR = PROJECT_ROOT / "yolov5"


def main():
    parser = argparse.ArgumentParser(
        description="Resume an interrupted YOLOv5 training run."
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Path to the interrupted run's last.pt",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resume command without executing it",
    )

    args = parser.parse_args()

    checkpoint = (
        PROJECT_ROOT / args.checkpoint
    ).resolve()

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    if not (YOLO_DIR / "train.py").is_file():
        raise FileNotFoundError(
            "YOLOv5 not found. Run scripts/setup.sh first."
        )

    run_dir = checkpoint.parent.parent
    config_path = run_dir / "experiment.yaml"

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing experiment configuration: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    env = os.environ.copy()

    if config["hardware"].get("mps_fallback", False):
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    else:
        env.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)

    command = [
        sys.executable,
        str(YOLO_DIR / "train.py"),
        "--resume",
        str(checkpoint),
    ]

    print("=== Resume YOLOv5 Training ===")
    print(f"Checkpoint: {checkpoint}")
    print(f"Run directory: {run_dir}")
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

    print("\nResumed training completed.")


if __name__ == "__main__":
    main()
