"""
View training logs and metrics.

Usage:
    python scripts/view_logs.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import os
from tensorboard.backend.event_processing import event_accumulator


def read_tensorboard_logs(log_dir):
    """Read TensorBoard logs and print metrics."""
    
    print("=" * 60)
    print(f"READING LOGS FROM: {log_dir}")
    print("=" * 60)
    
    if not os.path.exists(log_dir):
        print(f"\n✗ Log directory not found: {log_dir}")
        return
    
    # Find all version directories
    versions = []
    for item in os.listdir(log_dir):
        item_path = os.path.join(log_dir, item)
        if os.path.isdir(item_path):
            versions.append(item_path)
    
    if not versions:
        print(f"\n✗ No version directories found in {log_dir}")
        return
    
    print(f"\nFound {len(versions)} training run(s)\n")
    
    for version_dir in sorted(versions):
        version_name = os.path.basename(version_dir)
        
        # Find event files
        event_files = [f for f in os.listdir(version_dir) 
                      if f.startswith('events.out.tfevents')]
        
        if not event_files:
            print(f"{version_name}: No event files")
            continue
        
        event_file = os.path.join(version_dir, event_files[0])
        
        try:
            # Load events
            ea = event_accumulator.EventAccumulator(event_file)
            ea.Reload()
            
            # Get available tags
            scalars = ea.Tags()['scalars']
            
            print(f"\n{version_name}:")
            print(f"  Event file: {event_files[0]}")
            print(f"  Metrics available: {len(scalars)}")
            
            if scalars:
                print(f"\n  Scalar metrics:")
                for tag in sorted(scalars):
                    events = ea.Scalars(tag)
                    if events:
                        values = [e.value for e in events]
                        print(f"    - {tag}:")
                        print(f"        Steps: {len(values)}")
                        print(f"        Range: [{min(values):.4f}, {max(values):.4f}]")
                        print(f"        Last: {values[-1]:.4f}")
            else:
                print(f"  ⚠ No scalar metrics logged")
                
        except Exception as e:
            print(f"  ✗ Error reading: {e}")
    
    print("\n" + "=" * 60)


def main():
    """View logs from different training runs."""
    
    log_dirs = [
        'logs/centernet_event_drone',
        'logs/small_dataset_training',
    ]
    
    for log_dir in log_dirs:
        if os.path.exists(log_dir):
            read_tensorboard_logs(log_dir)
            print()
    
    # Also check for checkpoints
    print("=" * 60)
    print("CHECKPOINTS")
    print("=" * 60)
    
    if os.path.exists('checkpoints'):
        ckpts = sorted([f for f in os.listdir('checkpoints') if f.endswith('.ckpt')])
        if ckpts:
            print(f"\nFound {len(ckpts)} checkpoint(s):\n")
            for ckpt in ckpts:
                size = os.path.getsize(f'checkpoints/{ckpt}') / (1024 * 1024)
                mtime = os.path.getmtime(f'checkpoints/{ckpt}')
                from datetime import datetime
                time_str = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')
                print(f"  {ckpt}")
                print(f"    Size: {size:.1f} MB")
                print(f"    Modified: {time_str}\n")
        else:
            print("\n✗ No checkpoints found")
    else:
        print("\n✗ Checkpoints directory not found")
    
    print("=" * 60)
    print("\nTo view in TensorBoard:")
    print("  tensorboard --logdir logs/")
    print("  Then open: http://localhost:6006")
    print("=" * 60)


if __name__ == "__main__":
    main()
