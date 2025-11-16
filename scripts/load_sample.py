"""
Script to load and visualize a sample from the FRED dataset.

Usage:
    python scripts/load_sample.py --sample sample_01
    python scripts/load_sample.py --sample sample_01 --max_events 10000
    python scripts/load_sample.py --sample sample_01 --save_viz output.png
"""

import argparse
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from src.data.dat_decoder import load_events_from_dat_raw
from src.data.event_representation import events_to_voxel_grid, normalize_voxel_grid
from src.utils.viz import visualize_voxel_grid, visualize_events


def load_and_visualize_sample(sample_name: str,
                              data_root: str = "data/raw",
                              max_events: int = None,
                              num_bins: int = 5,
                              save_path: str = None):
    """
    Load and visualize a sample from the dataset.
    
    Args:
        sample_name: Name of sample folder (e.g., 'sample_01')
        data_root: Root data directory
        max_events: Maximum number of events to load
        num_bins: Number of temporal bins for voxel grid
        save_path: Optional path to save visualization
    """
    sample_path = Path(data_root) / sample_name
    event_dir = sample_path / "Event"
    
    dat_file = event_dir / "events.dat"
    raw_file = event_dir / "events.raw"
    
    if not dat_file.exists() or not raw_file.exists():
        print(f"Error: Event files not found in {event_dir}")
        print(f"Expected: {dat_file} and {raw_file}")
        return
    
    print(f"Loading events from {sample_name}...")
    events, header = load_events_from_dat_raw(str(dat_file), str(raw_file), max_events)
    
    print(f"Loaded {len(events['t'])} events")
    print(f"Sensor resolution: {header['width']}x{header['height']}")
    print(f"Time range: {events['t'].min()} - {events['t'].max()} μs")
    print(f"Duration: {(events['t'].max() - events['t'].min()) / 1e6:.3f} seconds")
    
    if len(events['t']) > 0:
        print(f"\nEvent statistics:")
        print(f"  Positive events: {(events['p'] > 0).sum()}")
        print(f"  Negative events: {(events['p'] < 0).sum()}")
        print(f"  X range: [{events['x'].min()}, {events['x'].max()}]")
        print(f"  Y range: [{events['y'].min()}, {events['y'].max()}]")
        
        print(f"\nCreating voxel grid with {num_bins} bins...")
        voxel = events_to_voxel_grid(
            events,
            num_bins=num_bins,
            width=header['width'],
            height=header['height']
        )
        
        voxel = normalize_voxel_grid(voxel, method='zscore')
        
        print(f"Voxel grid shape: {voxel.shape}")
        print(f"Voxel value range: [{voxel.min():.3f}, {voxel.max():.3f}]")
        
        print("\nVisualizing...")
        visualize_voxel_grid(voxel, save_path=save_path, title=f"{sample_name} - Voxel Grid")
        
        if save_path:
            print(f"Saved visualization to {save_path}")
        
        event_viz_path = None
        if save_path:
            event_viz_path = save_path.replace('.png', '_events.png')
        
        visualize_events(
            events,
            width=header['width'],
            height=header['height'],
            save_path=event_viz_path
        )
        
        if event_viz_path:
            print(f"Saved event visualization to {event_viz_path}")
    else:
        print("No events found in file!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and visualize FRED sample")
    parser.add_argument("--sample", type=str, required=True,
                       help="Sample name (e.g., sample_01)")
    parser.add_argument("--data_root", type=str, default="data/raw",
                       help="Path to data root directory")
    parser.add_argument("--max_events", type=int, default=None,
                       help="Maximum number of events to load")
    parser.add_argument("--num_bins", type=int, default=5,
                       help="Number of temporal bins")
    parser.add_argument("--save_viz", type=str, default=None,
                       help="Path to save visualization")
    
    args = parser.parse_args()
    
    load_and_visualize_sample(
        sample_name=args.sample,
        data_root=args.data_root,
        max_events=args.max_events,
        num_bins=args.num_bins,
        save_path=args.save_viz
    )
