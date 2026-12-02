# YOLOv5 MPS Benchmark

A configuration-driven framework for training, evaluating, and benchmarking YOLOv5 object detection models on Apple Silicon using PyTorch's Metal Performance Shaders (MPS) backend.

The project investigates the trade-offs between model quality and computational efficiency, with an initial focus on driver drowsiness and distraction detection.

## Project Objectives

- Establish reproducible YOLOv5 training experiments on Apple Silicon.
- Investigate MPS compatibility, hardware utilization, and training performance.
- Benchmark training throughput, execution time, and memory consumption.
- Evaluate the impact of training configurations on detection accuracy.
- Compare batch sizes, data loading strategies, optimizers, and image resolutions.
- Explore trade-offs between computational efficiency and model quality.
- Maintain consistent experiment configurations and benchmark results.
- Develop a reusable training, evaluation, and inference workflow.

## Current Features

- Pinned upstream YOLOv5 implementation.
- MPS compatibility patch.
- Configuration-driven dataset and experiment management.
- Automated Roboflow dataset preparation and local dataset import.
- Training and checkpoint resume interfaces.
- Model evaluation and inference scripts.
- Independent experiment output directories.
- Historical baseline preservation.
- End-to-end pipeline smoke testing.

## Repository Structure

```text
yolov5-mps-benchmark/
├── configs/
│   ├── datasets/
│   ├── experiments/
│   └── yolov5_commit.txt
├── scripts/
│   ├── setup.sh
│   ├── download_dataset.py
│   ├── train.py
│   ├── resume.py
│   ├── evaluate.py
│   └── detect.py
├── patches/
├── environment/
├── benchmarks/
├── results/
├── notebooks/
├── .env.example
├── .gitignore
├── .python-version
├── requirements.txt
├── LICENSE
└── README.md
```

The upstream YOLOv5 repository, datasets, generated checkpoints, private credentials, and local experiment outputs are excluded from version control.

## Environment

The initial development and testing environment uses:

- Apple Silicon M3
- Python 3.11
- PyTorch
- MPS acceleration

The upstream YOLOv5 revision is recorded in `configs/yolov5_commit.txt`.

Historical environment information is preserved under `environment/historical_baseline/`.

## Installation

Clone the repository:

```bash
git clone https://github.com/athenayun/yolov5-mps-benchmark.git
cd yolov5-mps-benchmark
```

Create and activate a Python virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies and prepare the pinned YOLOv5 implementation:

```bash
bash scripts/setup.sh
```

Verify MPS availability:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

## Dataset

The initial experiments use the Drowsiness v11 dataset from Roboflow Universe.

- Task: Object detection
- Dataset version: 11
- Number of classes: 7
- License: CC BY 4.0

Classes:

| ID | Class |
|---|---|
| 0 | awake |
| 1 | distracted |
| 2 | drowsy |
| 3 | head drop |
| 4 | phone |
| 5 | smoking |
| 6 | yawn |

Dataset source: [Roboflow Universe — Drowsiness v11](https://universe.roboflow.com/saujanya-shankar/drowsiness-sgvf2/dataset/11)

### Download from Roboflow

Create a local environment file:

```bash
cp -n .env.example .env
```

Add your private Roboflow API key to `.env`:

```bash
ROBOFLOW_API_KEY="your_api_key"
```

Load the environment variable:

```bash
source .env
export ROBOFLOW_API_KEY
```

Prepare the dataset:

```bash
python scripts/download_dataset.py \
    --config configs/datasets/drowsiness.yaml
```

### Import an Existing Dataset

Alternatively, import a previously downloaded dataset:

```bash
python scripts/download_dataset.py \
    --config configs/datasets/drowsiness.yaml \
    --local-path /path/to/existing/dataset
```

## Training

Training experiments are defined using YAML configuration files.

Preview the training command:

```bash
python scripts/train.py \
    --config configs/experiments/drowsiness/B01.yaml \
    --run-id run_001 \
    --dry-run
```

Start training:

```bash
python scripts/train.py \
    --config configs/experiments/drowsiness/B01.yaml \
    --run-id run_001
```

Override selected training parameters:

```bash
python scripts/train.py \
    --config configs/experiments/drowsiness/B01.yaml \
    --run-id run_002 \
    --epochs 20 \
    --batch-size 8
```

Each run is stored independently under:

```text
runs/<dataset_id>/<experiment_id>/<run_id>/
```

## Resume Training

Resume an interrupted training run using a checkpoint that retains its optimizer state:

```bash
python scripts/resume.py \
    --checkpoint runs/drowsiness_v11/B01/run_001/weights/last.pt
```

Completed checkpoints with stripped optimizer states may be used for fine-tuning but do not support exact training resumption.

## Evaluation

Evaluate a trained model on the validation dataset:

```bash
python scripts/evaluate.py \
    --weights runs/drowsiness_v11/B01/run_001/weights/best.pt \
    --dataset-config configs/datasets/drowsiness.yaml \
    --split val \
    --name B01_validation
```

Evaluation metrics include:

- Precision
- Recall
- mAP@50
- mAP@50–95
- Per-class detection performance

## Inference

Run inference on an image, video, or directory:

```bash
python scripts/detect.py \
    --weights runs/drowsiness_v11/B01/run_001/weights/best.pt \
    --source /path/to/input \
    --name B01_inference \
    --save-txt \
    --save-conf
```

Generated predictions are stored under `outputs/inference/`.


## Historical Baseline

The initial historical baseline (B00) was trained using YOLOv5s on Apple Silicon with MPS acceleration.

| Configuration | Value |
|---|---|
| Model | YOLOv5s |
| Dataset | Drowsiness v11 |
| Number of classes | 7 |
| Device | MPS |
| Image size | 640 |
| Batch size | 8 |
| Epochs | 10 |


### Final-Epoch Results

| Metric | Value |
|---|---:|
| Precision | 0.8205 |
| Recall | 0.7139 |
| mAP@50 | 0.7600 |
| mAP@50–95 | 0.3955 |

Historical training results are preserved in `results/baseline/`.

The consolidated benchmark record is maintained in `benchmarks/benchmark_results.csv`.

B00 represents a historical reference rather than a fully controlled, independently reproduced benchmark.

## Experiment Roadmap

| Experiment | Objective | Status |
|---|---|---|
| B00 | Historical baseline | Completed |
| SMOKE | End-to-end pipeline verification | Completed |
| B01 | Controlled MPS baseline | Planned |
| B02 | Batch size optimization | Planned |
| B03 | DataLoader workers optimization | Planned |
| B04 | Training duration optimization | Planned |
| B05 | Optimizer comparison | Planned |
| B06 | Image resolution comparison | Planned |

## Benchmarking Scope

Future experiments will investigate two complementary dimensions.

**Model performance**

- Detection accuracy
- Precision and recall
- Per-class average precision
- Localization quality
- Training convergence
- Error analysis

**System performance**

- Training throughput
- Epoch execution time
- MPS memory consumption
- Data loading efficiency
- Inference latency
- CPU and MPS performance comparison


## Current Limitations

- Full-scale controlled benchmark experiments are pending.
- Exact interrupted checkpoint resumption has not yet been runtime-verified.
- Automated Roboflow download has not yet been end-to-end verified.
- Automated system performance monitoring is under development.
- MPS fallback may execute unsupported operations on the CPU.
- MPS training does not guarantee strict deterministic reproducibility.
- Dependency versions are not yet fully locked.
- Historical environment information was recorded retrospectively and may not fully represent the original B00 training environment.


## Acknowledgments

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) — upstream object detection, training, evaluation, and inference implementation.
- [PyTorch](https://pytorch.org/) — deep learning framework and Metal Performance Shaders (MPS) backend.
- [Roboflow Universe — Drowsiness Dataset v11](https://universe.roboflow.com/saujanya-shankar/drowsiness-sgvf2/dataset/11) — initial experimental dataset, licensed under CC BY 4.0.

This project uses the upstream YOLOv5 implementation as its training and inference engine. Project-specific orchestration, experiment configurations, compatibility patches, and benchmark analysis are maintained independently.

## License

This project's source code is licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE).

Third-party software, pretrained model weights, and datasets remain subject to their respective licenses.

- **Ultralytics YOLOv5:** AGPL-3.0, subject to the license of the pinned upstream revision.
- **Roboflow Drowsiness Dataset v11:** CC BY 4.0.

See the [LICENSE](LICENSE) file for the full license text.