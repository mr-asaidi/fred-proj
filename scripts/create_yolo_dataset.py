"""
Create windowed dataset using YOLO annotations (properly normalized).

This uses Event_YOLO/*.txt files which have normalized coordinates [0, 1].

Usage:
    python scripts/create_yolo_dataset.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from src.data.dat_decoder import DatDecoder, RawEventDecoder
from src.data.event_representation import events_to_voxel_grid, normalize_voxel_grid
import pickle
from tqdm import tqdm
import re


def parse_yolo_annotation(yolo_file):
    """Parse YOLO format annotation file."""
    with open(yolo_file, 'r') as f:
        line = f.readline().strip()
    
    if not line:
        return None
    
    parts = line.split()
    if len(parts) != 5:
        return None
    
    class_id = int(parts[0])
    cx = float(parts[1])
    cy = float(parts[2])
    w = float(parts[3])
    h = float(parts[4])
    
    # YOLO format is already normalized [0, 1]
    return np.array([cx, cy, w, h], dtype=np.float32)


def get_timestamp_from_filename(filename):
    """Extract timestamp from YOLO filename."""
    # Format: Video_1_frame_15499845.txt
    match = re.search(r'frame_(\d+)', filename)
    if match:
        return int(match.group(1))  # microseconds
    return None


def load_yolo_annotations(yolo_dir):
    """Load all YOLO annotations with timestamps."""
    yolo_dir = Path(yolo_dir)
    annotations = []
    
    for yolo_file in yolo_dir.glob("*.txt"):
        timestamp_us = get_timestamp_from_filename(yolo_file.name)
        if timestamp_us is None:
            continue
        
        bbox = parse_yolo_annotation(yolo_file)
        if bbox is None:
            continue
        
        annotations.append({
            'timestamp_us': timestamp_us,
            'bbox': bbox
        })
    
    return sorted(annotations, key=lambda x: x['timestamp_us'])


def find_bbox_for_window(window_center_us, annotations, tolerance_us=50000):
    """Find bounding box closest to window center time."""
    if not annotations:
        return None
    
    # Find closest annotation
    min_diff = float('inf')
    closest_bbox = None
    
    for ann in annotations:
        diff = abs(ann['timestamp_us'] - window_center_us)
        if diff < min_diff and diff < tolerance_us:
            min_diff = diff
            closest_bbox = ann['bbox']
    
    return closest_bbox


def create_yolo_windowed_samples(sample_dir, output_dir, window_duration_ms=10, stride_ms=20, num_bins=5):
    """
    Create training samples using YOLO annotations.
    
    Args:
        sample_dir: Path to sample (e.g., data/raw/sample_02)
        output_dir: Where to save processed samples
        window_duration_ms: Duration of each time window in milliseconds
        stride_ms: Stride between windows in milliseconds
        num_bins: Number of temporal bins for voxel grid
    """
    sample_dir = Path(sample_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nProcessing: {sample_dir.name}")
    print("=" * 60)
    
    # Load events
    dat_file = sample_dir / "Event" / "events.dat"
    raw_file = sample_dir / "Event" / "events.raw"
    
    if not dat_file.exists() or not raw_file.exists():
        print(f"✗ Event files not found")
        return 0
    
    print(f"Loading events from {dat_file}...")
    dat_decoder = DatDecoder(str(dat_file))
    width, height = dat_decoder.get_sensor_resolution()
    
    raw_decoder = RawEventDecoder(str(raw_file), width=width, height=height)
    events = raw_decoder.decode_events()
    header = dat_decoder.header
    
    print(f"✓ Loaded {len(events['t'])} events")
    print(f"  Sensor: {header['width']}x{header['height']}")
    print(f"  Duration: {(events['t'].max() - events['t'].min()) / 1000:.2f} ms")
    
    # Load YOLO annotations
    yolo_dir = sample_dir / "Event_YOLO"
    if not yolo_dir.exists():
        print(f"✗ No Event_YOLO directory found")
        return 0
    
    annotations = load_yolo_annotations(yolo_dir)
    print(f"✓ Loaded {len(annotations)} YOLO annotations")
    
    if len(annotations) == 0:
        print(f"✗ No valid YOLO annotations")
        return 0
    
    print(f"  Time range: {annotations[0]['timestamp_us']/1000:.1f} - {annotations[-1]['timestamp_us']/1000:.1f} ms")
    
    # Convert event timestamps to microseconds for matching with YOLO
    t_us = events['t'].astype(np.float64)
    t_start = t_us.min()
    t_end = t_us.max()
    
    print(f"\nCreating time windows...")
    print(f"  Window duration: {window_duration_ms} ms")
    print(f"  Stride: {stride_ms} ms")
    print(f"  Temporal bins: {num_bins}")
    
    samples_created = 0
    samples_with_bbox = 0
    
    # Convert to microseconds for window sliding
    window_duration_us = window_duration_ms * 1000
    stride_us = stride_ms * 1000
    
    # Slide window over the event stream
    window_starts = np.arange(t_start, t_end - window_duration_us, stride_us)
    
    for window_idx, window_start in enumerate(tqdm(window_starts, desc="Creating samples")):
        window_end = window_start + window_duration_us
        window_center = (window_start + window_end) / 2
        
        # Extract events in this window
        mask = (t_us >= window_start) & (t_us < window_end)
        
        if mask.sum() < 100:  # Skip windows with too few events
            continue
        
        # Find corresponding bounding box
        bbox = find_bbox_for_window(window_center, annotations, tolerance_us=50000)
        
        if bbox is None:
            continue  # Only save samples with annotations
        
        window_events = {
            't': events['t'][mask],
            'x': events['x'][mask],
            'y': events['y'][mask],
            'p': events['p'][mask]
        }
        
        # Create voxel grid
        voxel = events_to_voxel_grid(
            window_events,
            num_bins=num_bins,
            width=header['width'],
            height=header['height']
        )
        
        voxel = normalize_voxel_grid(voxel, method='zscore')
        
        # Compress voxel grid to save space (float32 -> float16)
        voxel = voxel.astype(np.float16)
        
        # Save sample (bbox already normalized from YOLO)
        sample_data = {
            'voxel': voxel,
            'bbox': bbox.astype(np.float16),  # Already normalized [0, 1]
            'width': np.uint16(header['width']),
            'height': np.uint16(header['height']),
        }
        
        output_file = output_dir / f"{sample_dir.name}_window_{window_idx:06d}.pkl"
        with open(output_file, 'wb') as f:
            pickle.dump(sample_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        samples_created += 1
        samples_with_bbox += 1
    
    print(f"\n✓ Created {samples_created} samples")
    print(f"  All samples have valid YOLO bboxes (normalized [0, 1])")
    
    return samples_created


def main():
    """Process all samples."""
    
    print("=" * 60)
    print("YOLO-BASED WINDOWED DATASET CREATION")
    print("=" * 60)
    
    data_root = Path("data/raw")
    output_root = Path("data/processed/yolo_windowed")
    
    samples = sorted([d for d in data_root.iterdir() if d.is_dir() and d.name.startswith('sample_')])
    
    print(f"\nFound {len(samples)} samples:")
    for s in samples:
        yolo_dir = s / "Event_YOLO"
        if yolo_dir.exists():
            n_yolo = len(list(yolo_dir.glob("*.txt")))
            print(f"  - {s.name} ({n_yolo} YOLO annotations)")
        else:
            print(f"  - {s.name} (no YOLO annotations)")
    
    total_created = 0
    
    for sample_dir in samples:
        n_created = create_yolo_windowed_samples(
            sample_dir,
            output_root,
            window_duration_ms=10,
            stride_ms=20,
            num_bins=5
        )
        total_created += n_created
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\nTotal samples created: {total_created}")
    print(f"Output directory: {output_root}")
    
    # Estimate size
    if total_created > 0:
        import os
        sample_files = list(output_root.glob("*.pkl"))
        if sample_files:
            avg_size = os.path.getsize(sample_files[0]) / (1024 * 1024)  # MB
            total_size = avg_size * total_created
            print(f"\nEstimated dataset size: ~{total_size:.1f} MB ({avg_size:.2f} MB per sample)")
    
    print("\nBboxes are properly normalized [0, 1] from YOLO format!")
    print("\nNext steps:")
    print("  1. Train: python scripts/train_preprocessed.py --pkl_dir data/processed/yolo_windowed --epochs 100")
    print("  2. This should work much better with correct bbox normalization!")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
