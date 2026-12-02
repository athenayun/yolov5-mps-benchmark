#!/usr/bin/env bash

set -euo pipefail

# Resolve project root independently of working directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

YOLO_DIR="$PROJECT_ROOT/yolov5"
COMMIT_FILE="$PROJECT_ROOT/configs/yolov5_commit.txt"
PATCH_FILE="$PROJECT_ROOT/patches/mps_compatibility.patch"

YOLO_REPO="https://github.com/ultralytics/yolov5.git"

# Read the pinned upstream commit
YOLO_COMMIT="$(tr -d '[:space:]' < "$COMMIT_FILE")"

echo "=== YOLOv5 Setup ==="
echo "Target commit: $YOLO_COMMIT"

# Clone upstream repository if necessary
if [ ! -d "$YOLO_DIR" ]; then
    echo "Cloning YOLOv5..."
    git clone "$YOLO_REPO" "$YOLO_DIR"
fi

# Verify the directory is a standalone Git repository
if [ ! -e "$YOLO_DIR/.git" ]; then
    echo "Error: YOLOv5 directory is not a Git repository."
    exit 1
fi

# Check current revision
CURRENT_COMMIT="$(git -C "$YOLO_DIR" rev-parse HEAD)"

if [ "$CURRENT_COMMIT" != "$YOLO_COMMIT" ]; then

    if [ -n "$(git -C "$YOLO_DIR" status --porcelain)" ]; then
        echo "Error: YOLOv5 contains local changes."
        echo "Resolve them before switching revisions."
        exit 1
    fi

    echo "Checking out pinned commit..."
    git -C "$YOLO_DIR" fetch origin
    git -C "$YOLO_DIR" checkout --detach "$YOLO_COMMIT"
fi

# Apply MPS compatibility patch
if git -C "$YOLO_DIR" apply --reverse --check "$PATCH_FILE" 2>/dev/null; then

    echo "MPS compatibility patch already applied."

elif git -C "$YOLO_DIR" apply --check "$PATCH_FILE"; then

    echo "Applying MPS compatibility patch..."
    git -C "$YOLO_DIR" apply "$PATCH_FILE"

else

    echo "Error: MPS compatibility patch cannot be applied."
    exit 1

fi

# Install dependencies
echo "Installing dependencies..."

python -m pip install -r "$YOLO_DIR/requirements.txt"
python -m pip install -r "$PROJECT_ROOT/requirements.txt"

echo ""
echo "=== Setup completed successfully ==="
