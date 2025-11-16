"""
Create multiple training samples from coordinate-annotated event data.

This script creates time-windowed samples from events with bbox annotations.

Usage:
    python scripts/create_windowed_dataset.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from src.data.dat_decoder import DatDecoder, RawEventDecoder
from src.data.event_representation import events_to_voxel_grid, normalize_voxel_grid
import pickle
from tqdm import tqdm


def load_coordinates(coord_file):
    """Load bounding box coordinates from file."""
    coords = []
    with open(coord_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Format: timestamp: x1, y1, x2, y2
            parts = line.split(':')
            if len(parts) != 2:
                continue
            
            timestamp_ms = float(parts[0]) * 1000  # Convert to ms
            bbox_str = parts[1].strip()
            coords_vals = [float(x.strip()) for x in bbox_str.split(',')]
            
            if len(coords_vals) == 4:
                x1, y1, x2, y2 = coords_vals
                # Convert corner format to center format
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                w = x2 - x1
                h = y2 - y1
                
                coords.append({
                    'timestamp_ms': timestamp_ms,
                    'bbox': np.array([cx, cy, w, h], dtype=np.float32)
                })
    
    return sorted(coords, key=lambda x: x['timestamp_ms'])


def find_bbox_for_window(window_center_ms, coords, tolerance_ms=50):
    """Find bounding box closest to window center time."""
    if not coords:
        return None
    
    # Find closest annotation
    min_diff = float('inf')
    closest_bbox = None
    
    for coord in coords:
        diff = abs(coord['timestamp_ms'] - window_center_ms)
        if diff < min_diff and diff < tolerance_ms:
            min_diff = diff
            closest_bbox = coord['bbox']
    
    return closest_bbox


def create_windowed_samples(sample_dir, output_dir, window_duration_ms=10, stride_ms=20, num_bins=5):
    """
    Create multiple training samples from one event file.
    
    Args:
        sample_dir: Path to sample (e.g., data/raw/sample_02)
        output_dir: Where to save processed samples
        window_duration_ms: Duration of each time window in milliseconds
        stride_ms: Stride between windows in milliseconds (larger = fewer samples)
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
    
    # Load coordinates
    coord_file = sample_dir / "coordinates.txt"
    if not coord_file.exists():
        print(f"✗ No coordinates.txt found")
        return 0
    
    coords = load_coordinates(coord_file)
    print(f"✓ Loaded {len(coords)} bounding box annotations")
    print(f"  Time range: {coords[0]['timestamp_ms']:.1f} - {coords[-1]['timestamp_ms']:.1f} ms")
    
    # Convert event timestamps to milliseconds
    t_ms = events['t'] / 1000.0
    t_start = t_ms.min()
    t_end = t_ms.max()
    
    print(f"\nCreating time windows...")
    print(f"  Window duration: {window_duration_ms} ms")
    print(f"  Stride: {stride_ms} ms")
    print(f"  Temporal bins: {num_bins}")
    
    samples_created = 0
    samples_with_bbox = 0
    
    # Slide window over the event stream
    window_starts = np.arange(t_start, t_end - window_duration_ms, stride_ms)
    
    for window_idx, window_start in enumerate(tqdm(window_starts, desc="Creating samples")):
        window_end = window_start + window_duration_ms
        window_center = (window_start + window_end) / 2
        
        # Extract events in this window
        mask = (t_ms >= window_start) & (t_ms < window_end)
        
        if mask.sum() < 100:  # Skip windows with too few events
            continue
        
        # Skip if no bbox nearby (save space)
        bbox = find_bbox_for_window(window_center, coords, tolerance_ms=50)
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
        
        # Save sample (compressed)
        sample_data = {
            'voxel': voxel,  # float16, shape (5, 480, 640) = ~1.5 MB
            'bbox': bbox.astype(np.float16),
            'width': np.uint16(header['width']),
            'height': np.uint16(header['height']),
        }
        
        output_file = output_dir / f"{sample_dir.name}_window_{window_idx:06d}.pkl"
        with open(output_file, 'wb') as f:
            pickle.dump(sample_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        samples_created += 1
        samples_with_bbox += 1
    
    print(f"\n✓ Created {samples_created} samples")
    print(f"  With bbox: {samples_with_bbox} ({samples_with_bbox/samples_created*100:.1f}%)")
    print(f"  Without bbox: {samples_created - samples_with_bbox}")
    
    return samples_created


def main():
    """Process all samples."""
    
    print("=" * 60)
    print("WINDOWED DATASET CREATION")
    print("=" * 60)
    
    data_root = Path("data/raw")
    output_root = Path("data/processed/windowed")
    
    samples = sorted([d for d in data_root.iterdir() if d.is_dir() and d.name.startswith('sample_')])
    
    print(f"\nFound {len(samples)} samples:")
    for s in samples:
        print(f"  - {s.name}")
    
    total_created = 0
    
    for sample_dir in samples:
        n_created = create_windowed_samples(
            sample_dir,
            output_root,
            window_duration_ms=10,
            stride_ms=20,  # Increased from 5ms -> fewer samples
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
    
    print("\nTo use this dataset:")
    print("  1. Load .pkl files with pickle")
    print("  2. Voxel grids are already preprocessed (float16)")
    print("  3. Train with much more data!")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
