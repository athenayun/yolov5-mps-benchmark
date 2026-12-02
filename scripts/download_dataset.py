
import argparse
import os
import shutil
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path):
    """Load dataset configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config["nc"] != len(config["names"]):
        raise ValueError("Class count does not match class names.")

    return config


def validate_dataset(dataset_dir, config):
    """Verify that required image and label directories exist."""
    for split in ("train", "val", "test"):
        relative_path = config["paths"].get(split)

        if not relative_path:
            continue

        image_dir = dataset_dir / relative_path
        label_dir = image_dir.parent / "labels"

        if not image_dir.is_dir():
            raise FileNotFoundError(
                f"Missing image directory: {image_dir}"
            )

        if not label_dir.is_dir():
            raise FileNotFoundError(
                f"Missing label directory: {label_dir}"
            )

        print(f"[OK] {split}: images and labels found")


def import_local_dataset(local_path, dataset_dir, config):
    """Copy an existing dataset into the project."""
    local_path = Path(local_path).expanduser().resolve()

    if not local_path.is_dir():
        raise FileNotFoundError(local_path)

    validate_dataset(local_path, config)

    print(f"Importing local dataset from: {local_path}")

    shutil.copytree(local_path, dataset_dir)


def download_roboflow_dataset(config, dataset_dir):
    """Download a dataset from Roboflow."""
    from roboflow import Roboflow

    api_key = os.getenv("ROBOFLOW_API_KEY")

    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY environment variable is missing."
        )

    source = config["source"]

    rf = Roboflow(api_key=api_key)

    project = rf.workspace(
        source["workspace"]
    ).project(
        source["project"]
    )

    version = project.version(source["version"])

    version.download(
        source["format"],
        location=str(dataset_dir),
    )


def generate_yolo_yaml(dataset_dir, config):
    """Generate a YOLOv5-compatible dataset YAML."""
    data = {
        "path": str(dataset_dir.resolve()),
        "train": config["paths"]["train"],
        "val": config["paths"]["val"],
        "nc": config["nc"],
        "names": config["names"],
    }

    if config["paths"].get("test"):
        data["test"] = config["paths"]["test"]

    output_path = dataset_dir / "data.yaml"

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a dataset for YOLOv5 training."
    )

    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to dataset configuration YAML",
    )

    parser.add_argument(
        "--local-path",
        type=Path,
        default=None,
        help="Import an existing local dataset instead of downloading",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    dataset_dir = (
        PROJECT_ROOT / config["paths"]["root"]
    ).resolve()

    dataset_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"Dataset ID: {config['dataset_id']}")

    if dataset_dir.exists():
        print("Dataset already exists. Reusing existing files.")

    elif args.local_path:
        import_local_dataset(
            args.local_path,
            dataset_dir,
            config,
        )

    elif config["source"]["provider"] == "roboflow":
        download_roboflow_dataset(config, dataset_dir)

    else:
        raise ValueError("Unsupported dataset provider.")

    validate_dataset(dataset_dir, config)

    yaml_path = generate_yolo_yaml(dataset_dir, config)

    print("\nDataset preparation completed.")
    print(f"Dataset directory: {dataset_dir}")
    print(f"YOLO configuration: {yaml_path}")


if __name__ == "__main__":
    main()
