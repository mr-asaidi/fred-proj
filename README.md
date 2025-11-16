# Event-Based Drone Detection & Tracking Using CenterNet

A real-time machine learning pipeline for detecting, tracking, and interpreting high-speed motion of drones using event camera data with CenterNet architecture.

## Overview

This project implements a complete pipeline for event-based drone detection using neuromorphic vision sensors. Event cameras provide microsecond-precision temporal resolution, making them ideal for high-speed object tracking. The system converts raw event streams into voxel grid representations and trains a lightweight CenterNet model for real-time drone detection.

## Features

- ✅ Complete event data processing pipeline (.dat/.raw to voxel grids)
- ✅ Efficient voxel grid representation with temporal binning
- ✅ Lightweight CenterNet architecture optimized for event data
- ✅ PyTorch Lightning training framework
- ✅ YOLO annotation support
- ✅ Multiple visualization tools
- ✅ Model export to ONNX
- ✅ Comprehensive evaluation metrics

## Project Structure

```
fred/
├── configs/               # Configuration files
│   ├── train.yaml        # Training configuration
│   ├── model/
│   │   └── centernet_small.yaml
│   └── data/
│       └── fred.yaml     # Dataset configuration
├── data/
│   ├── raw/              # Original dataset
│   │   ├── sample_01/
│   │   │   ├── Event/
│   │   │   │   ├── events.dat
│   │   │   │   └── events.raw
│   │   │   ├── Event_YOLO/
│   │   │   │   └── *.txt
│   │   │   ├── RGB/
│   │   │   └── RGB_YOLO/
│   │   └── sample_02/
│   │       └── ...
│   └── processed/        # Preprocessed voxels
├── notebooks/            # Jupyter notebooks for exploration
├── scripts/              # Utility scripts
│   ├── inspect_dataset.py
│   ├── load_sample.py
│   ├── prepare_dataset.py
│   ├── export_onnx.py
│   └── benchmark_inference.py
├── src/
│   ├── data/
│   │   ├── dat_decoder.py           # DAT/RAW file decoder
│   │   ├── event_representation.py  # Voxel grid conversion
│   │   ├── fred_dataset.py          # PyTorch dataset
│   │   └── fred_datamodule.py       # Lightning datamodule
│   ├── models/centernet/
│   │   ├── backbone_resnet18.py     # ResNet-18 backbone
│   │   ├── centernet_head.py        # Detection heads
│   │   ├── centernet_small.py       # Complete model
│   │   ├── loss.py                  # CenterNet loss
│   │   └── decoder.py               # Detection decoder
│   ├── utils/
│   │   ├── box_utils.py             # Bounding box utilities
│   │   ├── viz.py                   # Visualization tools
│   │   ├── event_utils.py           # Event processing utilities
│   │   └── paths.py                 # Path management
│   └── training/
│       ├── train_centernet.py       # Training script
│       ├── eval.py                  # Evaluation script
│       └── callbacks.py             # Training callbacks
├── requirements.txt
└── README.md
```

## Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd fred

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset Structure

Place your FRED dataset in `data/raw/` with the following structure:

```
data/raw/
├── sample_01/
│   ├── Event/
│   │   ├── events.dat  # Header file with sensor metadata
│   │   └── events.raw  # Binary event data (8 bytes per event)
│   ├── Event_YOLO/
│   │   └── *.txt       # YOLO format annotations (class cx cy w h)
│   ├── RGB/            # Optional RGB frames
│   └── RGB_YOLO/       # Optional RGB annotations
├── sample_02/
│   └── ...
```

### Event Data Format

- **DAT file**: ASCII header with sensor resolution and metadata
- **RAW file**: Binary file with 8-byte event records
  - Bytes 0-3: timestamp (uint32, microseconds)
  - Bytes 4-7: packed word (uint32)
    - Bits 0-13: x coordinate (14 bits)
    - Bits 14-27: y coordinate (14 bits)
    - Bits 28-31: polarity (4 bits, >0=ON, 0=OFF)

## Quick Start

### 1. Inspect Dataset

```bash
# View dataset summary
python scripts/inspect_dataset.py --data_root data/raw

# Inspect specific sample
python scripts/inspect_dataset.py --data_root data/raw --sample sample_01
```

### 2. Visualize Sample

```bash
# Load and visualize a sample
python scripts/load_sample.py --sample sample_01 --max_events 100000

# Save visualization
python scripts/load_sample.py --sample sample_01 --save_viz output.png
```

### 3. Preprocess Dataset (Optional)

```bash
# Convert raw events to voxel grids
python scripts/prepare_dataset.py \
    --data_root data/raw \
    --output data/processed \
    --num_bins 5 \
    --normalization zscore
```

### 4. Train Model

```bash
# Train with default configuration
python src/training/train_centernet.py --config configs/train.yaml

# Monitor training with TensorBoard
tensorboard --logdir logs/
```

### 5. Evaluate Model

```bash
# Evaluate on test set
python src/training/eval.py \
    --checkpoint checkpoints/best.ckpt \
    --data_root data/raw
```

### 6. Export Model

```bash
# Export to ONNX for deployment
python scripts/export_onnx.py \
    --checkpoint checkpoints/best.ckpt \
    --output model.onnx
```

### 7. Benchmark Inference

```bash
# Measure inference speed
python scripts/benchmark_inference.py \
    --checkpoint checkpoints/best.ckpt \
    --iterations 100
```

## Configuration

Edit `configs/train.yaml` to customize training:

```yaml
data:
  batch_size: 8
  temporal_bins: 5           # Number of voxel time bins
  window_duration_ms: 10     # Time window in milliseconds

model:
  backbone: "resnet18"       # or "simple"
  input_channels: 5          # Match temporal_bins
  num_classes: 1
  output_stride: 4

training:
  max_epochs: 100
  learning_rate: 1.0e-4
  loss_weights:
    heatmap: 1.0
    wh: 0.1
    offset: 1.0
```

## Usage Examples

### Load Dataset in Python

```python
from src.data.fred_dataset import FREDDataset
from torch.utils.data import DataLoader

# Create dataset
dataset = FREDDataset(
    data_root="data/raw",
    num_bins=5,
    window_duration_ms=10.0,
    normalization='zscore'
)

# Create dataloader
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

# Iterate through data
for voxels, targets in dataloader:
    # voxels: (B, 5, H, W) - batch of voxel grids
    # targets: list of dicts with 'bbox', 'class_id', 'width', 'height'
    pass
```

### Decode Event Files

```python
from src.data.dat_decoder import load_events_from_dat_raw

# Load events
events, header = load_events_from_dat_raw(
    "data/raw/sample_01/Event/events.dat",
    "data/raw/sample_01/Event/events.raw"
)

# events: dict with keys 't', 'x', 'y', 'p'
# header: dict with 'width', 'height', 'record_size'
```

### Create Voxel Grid

```python
from src.data.event_representation import events_to_voxel_grid, normalize_voxel_grid

# Convert events to voxel grid
voxel = events_to_voxel_grid(
    events,
    num_bins=5,
    width=640,
    height=480
)

# Normalize
voxel = normalize_voxel_grid(voxel, method='zscore')
```

## Model Architecture

The CenterNet model consists of:

1. **Backbone**: ResNet-18 or simple 3-layer CNN
2. **Upsampling**: 3 deconvolution layers (8x upsampling)
3. **Detection Heads**:
   - Heatmap head: predicts object centers
   - Width/Height head: predicts bounding box sizes
   - Offset head: predicts sub-pixel offsets

**Input**: Voxel grid (5, H, W)  
**Output**: 
- Heatmap (1, H/4, W/4)
- Box dimensions (2, H/4, W/4)
- Offsets (2, H/4, W/4)

## Loss Function

CenterNet loss combines:
- **Focal Loss** for heatmap (center point detection)
- **L1 Loss** for box dimensions
- **L1 Loss** for offset regression

```python
total_loss = λ_hm * L_heatmap + λ_wh * L_wh + λ_off * L_offset
```

Default weights: λ_hm=1.0, λ_wh=0.1, λ_off=1.0

## Performance

Typical inference times (ResNet-18 backbone):
- **GPU (NVIDIA RTX 3080)**: ~5-10 ms/frame (100-200 FPS)
- **CPU (Intel i7)**: ~50-100 ms/frame (10-20 FPS)

## Future Extensions

- [ ] Multi-object detection
- [ ] Velocity/motion prediction
- [ ] Event-based transformers
- [ ] Optical flow estimation
- [ ] Real-time tracking with trajectory prediction
- [ ] Multi-modal fusion (event + RGB)

## Citation

If you use this code, please cite:

```bibtex
@software{centernet_event_drone,
  title={Event-Based Drone Detection Using CenterNet},
  author={mr-asaidi},
  year={2025},
  url={https://github.com/mr-asaidi/fred-proj}
}
```

## License

MIT License

## Acknowledgments

- CenterNet: [Objects as Points](https://arxiv.org/abs/1904.07850)
- FRED Dataset
- Event camera technology: Prophesee Metavision

## Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com].
