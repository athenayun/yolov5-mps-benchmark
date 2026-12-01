# YOLOv5 MPS Benchmark

A reproducible machine learning engineering project investigating YOLOv5 training, evaluation, inference, and performance optimization on Apple Silicon using the PyTorch Metal Performance Shaders (MPS) backend.

Driver drowsiness detection is used as the initial object detection case study.

## Project Objectives

- Build a configurable and reproducible object detection pipeline.
- Investigate PyTorch MPS compatibility and hardware utilization.
- Benchmark training throughput, execution time, and memory consumption.
- Investigate batch size, image resolution, data loading, and caching strategies.
- Analyze model convergence, detection accuracy, and class-specific performance.
- Explore trade-offs between computational efficiency and model quality.

## Experimental Environment

| Component | Specification |
|---|---|
| Hardware | Apple MacBook Air M3 |
| CPU | 8 cores |
| Memory | 16 GB unified memory |
| Framework | PyTorch |
| Accelerator | Apple Silicon GPU (MPS) |
| Baseline model | YOLOv5s |
| Dataset | Roboflow Drowsiness v11 |

## Project Structure

| Directory | Description |
|---|---|
| `scripts/` | Executable ML pipeline |
| `src/` | Reusable Python modules |
| `configs/` | Dataset and experiment configurations |
| `patches/` | Upstream compatibility modifications |
| `notebooks/` | Learning and experimental analysis |
| `benchmarks/` | Performance benchmark results |
| `results/` | Curated experiment artifacts |
| `tests/` | Automated tests |
| `docs/` | Technical documentation |

## Project Status

Under active development.

- [x] Initial historical baseline training
- [ ] Reproducible environment setup
- [ ] Dataset preparation pipeline
- [ ] Configurable training pipeline
- [ ] Evaluation and inference pipeline
- [ ] Dataset exploration
- [ ] Model error analysis
- [ ] MPS performance benchmarking
- [ ] Model quality optimization
- [ ] Final evaluation and documentation

## Acknowledgments

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) — upstream object detection implementation.
- [Roboflow Drowsiness Dataset v11](https://universe.roboflow.com/saujanya-shankar/drowsiness-sgvf2/dataset/11) — initial experimental dataset, licensed under CC BY 4.0.

## License

This project's source code is licensed under AGPL-3.0. Third-party components and datasets retain their respective licenses.