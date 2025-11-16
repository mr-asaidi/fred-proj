"""
Utility functions to inspect and load FRED dataset structure.
Expects data to be organized as:
    data/raw/
        sample_01/
            Event/
                events.dat
                events.raw
            Event_YOLO/
                *.txt
            RGB/
                *.png
            RGB_YOLO/
                *.txt
        sample_02/
            ...
"""

from pathlib import Path
from typing import List, Dict
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.data.dat_decoder import DatDecoder, load_events_from_dat_raw


def find_all_samples(data_root: str) -> List[Path]:
    """
    Find all sample folders in data root.
    
    Args:
        data_root: Path to data/raw directory
        
    Returns:
        List of sample folder paths
    """
    data_path = Path(data_root)
    
    if not data_path.exists():
        print(f"Warning: {data_root} does not exist")
        return []
    
    sample_folders = [d for d in data_path.iterdir() if d.is_dir() and d.name.startswith('sample_')]
    
    return sorted(sample_folders)


def inspect_sample(sample_folder: Path) -> Dict:
    """
    Inspect a single sample folder and return metadata.
    
    Args:
        sample_folder: Path to sample folder (e.g., sample_01)
        
    Returns:
        Dictionary with sample metadata
    """
    info = {
        'name': sample_folder.name,
        'path': str(sample_folder),
        'has_events': False,
        'has_yolo': False,
        'has_rgb': False,
        'num_yolo_annotations': 0,
        'num_rgb_frames': 0,
        'event_info': {}
    }
    
    event_dir = sample_folder / "Event"
    if event_dir.exists():
        dat_file = event_dir / "events.dat"
        raw_file = event_dir / "events.raw"
        
        if dat_file.exists() and raw_file.exists():
            info['has_events'] = True
            
            decoder = DatDecoder(str(dat_file))
            width, height = decoder.get_sensor_resolution()
            record_size = decoder.get_record_size()
            
            raw_size_bytes = raw_file.stat().st_size
            num_events = raw_size_bytes // record_size
            
            info['event_info'] = {
                'dat_file': str(dat_file),
                'raw_file': str(raw_file),
                'width': width,
                'height': height,
                'record_size': record_size,
                'file_size_mb': raw_size_bytes / (1024 * 1024),
                'num_events': num_events
            }
    
    event_yolo_dir = sample_folder / "Event_YOLO"
    if event_yolo_dir.exists():
        yolo_files = list(event_yolo_dir.glob("*.txt"))
        if yolo_files:
            info['has_yolo'] = True
            info['num_yolo_annotations'] = len(yolo_files)
    
    rgb_dir = sample_folder / "RGB"
    if rgb_dir.exists():
        rgb_files = list(rgb_dir.glob("*.png"))
        if rgb_files:
            info['has_rgb'] = True
            info['num_rgb_frames'] = len(rgb_files)
    
    return info


def print_dataset_summary(data_root: str):
    """
    Print a summary of the dataset structure.
    
    Args:
        data_root: Path to data/raw directory
    """
    samples = find_all_samples(data_root)
    
    if not samples:
        print(f"No sample folders found in {data_root}")
        print("Expected structure: data/raw/sample_XX/Event/events.dat")
        return
    
    print(f"Found {len(samples)} samples in {data_root}\n")
    print("=" * 80)
    
    total_events = 0
    total_size_mb = 0
    
    for sample_folder in samples:
        info = inspect_sample(sample_folder)
        
        print(f"\n📁 {info['name']}")
        print(f"   Path: {info['path']}")
        
        if info['has_events']:
            ev = info['event_info']
            print(f"   ✓ Events: {ev['num_events']:,} events ({ev['file_size_mb']:.2f} MB)")
            print(f"     Resolution: {ev['width']}x{ev['height']}")
            print(f"     DAT: {ev['dat_file']}")
            print(f"     RAW: {ev['raw_file']}")
            total_events += ev['num_events']
            total_size_mb += ev['file_size_mb']
        else:
            print(f"   ✗ No event files found")
        
        if info['has_yolo']:
            print(f"   ✓ YOLO annotations: {info['num_yolo_annotations']} files")
        else:
            print(f"   ✗ No YOLO annotations")
        
        if info['has_rgb']:
            print(f"   ✓ RGB frames: {info['num_rgb_frames']} frames")
        else:
            print(f"   ✗ No RGB frames")
    
    print("\n" + "=" * 80)
    print(f"\nDataset Summary:")
    print(f"  Total samples: {len(samples)}")
    print(f"  Total events: {total_events:,}")
    print(f"  Total size: {total_size_mb:.2f} MB")
    print(f"  Avg events/sample: {total_events // len(samples):,}")


def load_sample_events(sample_folder: Path, max_events: int = None):
    """
    Load events from a sample folder.
    
    Args:
        sample_folder: Path to sample folder
        max_events: Maximum number of events to load (None for all)
        
    Returns:
        Tuple of (events dict, header dict)
    """
    event_dir = sample_folder / "Event"
    dat_file = event_dir / "events.dat"
    raw_file = event_dir / "events.raw"
    
    if not dat_file.exists() or not raw_file.exists():
        raise FileNotFoundError(f"Event files not found in {sample_folder}")
    
    return load_events_from_dat_raw(str(dat_file), str(raw_file), max_events)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Inspect FRED dataset structure")
    parser.add_argument("--data_root", type=str, default="data/raw",
                       help="Path to data root directory")
    parser.add_argument("--sample", type=str, default=None,
                       help="Specific sample to inspect (e.g., sample_01)")
    
    args = parser.parse_args()
    
    if args.sample:
        sample_path = Path(args.data_root) / args.sample
        if sample_path.exists():
            info = inspect_sample(sample_path)
            print(f"Sample: {info['name']}")
            print(f"Has events: {info['has_events']}")
            print(f"Has YOLO: {info['has_yolo']}")
            print(f"Has RGB: {info['has_rgb']}")
            if info['has_events']:
                print(f"\nEvent info:")
                for key, val in info['event_info'].items():
                    print(f"  {key}: {val}")
        else:
            print(f"Sample not found: {sample_path}")
    else:
        print_dataset_summary(args.data_root)
