"""
Preprocessing script to convert raw event data to voxel grids.

Usage:
    python scripts/prepare_dataset.py --data_root data/raw --output data/processed
"""

import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.data.dat_decoder import load_events_from_dat_raw
from src.data.event_representation import events_to_voxel_grid, normalize_voxel_grid


def prepare_dataset(data_root: str, 
                   output_root: str,
                   num_bins: int = 5,
                   normalization: str = 'zscore'):
    """
    Preprocess FRED dataset and save voxel grids.
    
    Args:
        data_root: Root directory containing sample folders
        output_root: Output directory for processed data
        num_bins: Number of temporal bins
        normalization: Normalization method
    """
    data_path = Path(data_root)
    output_path = Path(output_root)
    output_path.mkdir(parents=True, exist_ok=True)
    
    sample_folders = sorted([d for d in data_path.iterdir() 
                           if d.is_dir() and d.name.startswith('sample_')])
    
    print(f"Found {len(sample_folders)} samples in {data_root}")
    print(f"Output directory: {output_root}")
    print(f"Processing with {num_bins} temporal bins, normalization: {normalization}\n")
    
    for sample_folder in tqdm(sample_folders, desc="Processing samples"):
        event_dir = sample_folder / "Event"
        dat_file = event_dir / "events.dat"
        raw_file = event_dir / "events.raw"
        
        if not dat_file.exists() or not raw_file.exists():
            print(f"  Skipping {sample_folder.name}: missing event files")
            continue
        
        try:
            events, header = load_events_from_dat_raw(str(dat_file), str(raw_file))
            
            if len(events['t']) == 0:
                print(f"  Skipping {sample_folder.name}: no events")
                continue
            
            voxel = events_to_voxel_grid(
                events,
                num_bins=num_bins,
                width=header['width'],
                height=header['height']
            )
            
            voxel = normalize_voxel_grid(voxel, method=normalization)
            
            sample_output_dir = output_path / sample_folder.name
            sample_output_dir.mkdir(parents=True, exist_ok=True)
            
            np.save(sample_output_dir / "voxel.npy", voxel)
            
            metadata = {
                'width': header['width'],
                'height': header['height'],
                'num_events': len(events['t']),
                'num_bins': num_bins,
                'normalization': normalization
            }
            np.save(sample_output_dir / "metadata.npy", metadata)
            
        except Exception as e:
            print(f"  Error processing {sample_folder.name}: {e}")
            continue
    
    print(f"\nPreprocessing complete! Processed data saved to {output_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess FRED dataset")
    parser.add_argument("--data_root", type=str, default="data/raw",
                       help="Path to raw data root")
    parser.add_argument("--output", type=str, default="data/processed",
                       help="Path to output directory")
    parser.add_argument("--num_bins", type=int, default=5,
                       help="Number of temporal bins")
    parser.add_argument("--normalization", type=str, default="zscore",
                       choices=['zscore', 'minmax', 'none'],
                       help="Normalization method")
    
    args = parser.parse_args()
    
    prepare_dataset(
        data_root=args.data_root,
        output_root=args.output,
        num_bins=args.num_bins,
        normalization=args.normalization
    )
