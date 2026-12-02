
import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_DIR = PROJECT_ROOT / "yolov5"


def load_yaml(path):
    """Load a YAML configuration."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path):
    """Resolve paths relative to the project root."""
    return (PROJECT_ROOT / path).resolve()


def validate_identifier(value):
    """Prevent invalid identifiers and directory traversal."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Invalid identifier: {value}")

    return value


def validate_device(device):
    """Check whether the requested training device is available."""
    import torch

    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available.")

    elif device != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")


def create_run_directory(config, dataset_id, run_id):
    """Create an independent experiment run directory."""
    experiment_id = validate_identifier(
        config["experiment_id"]
    )

    dataset_id = validate_identifier(dataset_id)
    run_id = validate_identifier(run_id)

    run_dir = (
        resolve_path(config["output"]["root"])
        / dataset_id
        / experiment_id
        / run_id
    )

    if run_dir.exists():
        raise FileExistsError(
            f"Run already exists: {run_dir}\n"
            "Use a new run ID or resume an existing checkpoint."
        )

    run_dir.mkdir(parents=True)

    return run_dir


def build_command(config, data_yaml, run_dir, args):
    """Construct the upstream YOLOv5 training command."""
    training = config["training"]
    hardware = config["hardware"]

    weights = config["model"]["weights"]

    # Resolve custom weights relative to the project root.
    # Standard YOLOv5 pretrained filenames are handled upstream.
    if Path(weights).parent != Path("."):
        weights = str(resolve_path(weights))

    epochs = (
        args.epochs
        if args.epochs is not None
        else training["epochs"]
    )

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else training["batch_size"]
    )

    command = [
        sys.executable,
        str(YOLO_DIR / "train.py"),
        "--data", str(data_yaml),
        "--weights", weights,
        "--imgsz", str(training["image_size"]),
        "--batch-size", str(batch_size),
        "--epochs", str(epochs),
        "--workers", str(training["workers"]),
        "--optimizer", training["optimizer"],
        "--seed", str(training["seed"]),
        "--device", str(hardware["device"]),
        "--project", str(run_dir.parent),
        "--name", run_dir.name,
        "--exist-ok",
    ]

    return command


def main():
    parser = argparse.ArgumentParser(
        description="Run a configurable YOLOv5 training experiment."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Experiment configuration YAML",
    )

    parser.add_argument(
        "--run-id",
        default="run_001",
        help="Unique run identifier",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override configured training epochs",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override configured batch size",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command without starting training",
    )

    args = parser.parse_args()

    # Load experiment and dataset configurations
    config_path = resolve_path(args.config)
    config = load_yaml(config_path)

    dataset_config_path = resolve_path(
        config["dataset_config"]
    )

    dataset_config = load_yaml(dataset_config_path)

    dataset_id = validate_identifier(
        dataset_config["dataset_id"]
    )

    dataset_dir = resolve_path(
        dataset_config["paths"]["root"]
    )

    data_yaml = dataset_dir / "data.yaml"

    # Verify prerequisites
    if not (YOLO_DIR / "train.py").is_file():
        raise FileNotFoundError(
            "YOLOv5 not found. Run scripts/setup.sh first."
        )

    if not data_yaml.is_file():
        raise FileNotFoundError(
            "Dataset not prepared. Run download_dataset.py first."
        )

    validate_device(config["hardware"]["device"])

    experiment_id = validate_identifier(
        config["experiment_id"]
    )

    run_id = validate_identifier(args.run_id)

    run_dir = (
        resolve_path(config["output"]["root"])
        / dataset_id
        / experiment_id
        / run_id
    )

    command = build_command(
        config, data_yaml, run_dir, args
    )

    # Configure the training process environment
    env = os.environ.copy()

    if config["hardware"].get("mps_fallback", False):
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    else:
        env.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)

    print("=== YOLOv5 Training Experiment ===")
    print(f"Dataset: {dataset_id}")
    print(f"Experiment: {experiment_id}")
    print(f"Run: {run_id}")
    print(f"Output: {run_dir}")
    print("\nTraining command:")
    print(shlex.join(command), flush=True)

    if args.dry_run:
        print("\nDry run completed. No training started.")
        return

    run_dir = create_run_directory(
        config, dataset_id, run_id
    )

    # Preserve configurations used for this run
    shutil.copy2(
        config_path,
        run_dir / "experiment.yaml"
    )

    shutil.copy2(
        dataset_config_path,
        run_dir / "dataset_config.yaml"
    )

    shutil.copy2(
        data_yaml,
        run_dir / "data.yaml"
    )

    # Record the effective command, including CLI overrides
    (run_dir / "command.txt").write_text(
        shlex.join(command) + "\n",
        encoding="utf-8",
    )

    # Execute upstream training
    subprocess.run(
        command,
        cwd=YOLO_DIR,
        env=env,
        check=True,
    )

    print("\nTraining completed.")
    print(f"Results saved to: {run_dir}")


if __name__ == "__main__":
    main()
