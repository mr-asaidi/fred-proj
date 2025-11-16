"""
Example script demonstrating how to use the FRED dataset loader.

This shows how to:
1. Load samples from the updated directory structure
2. Iterate through the dataset
3. Access event data and annotations
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
from src.data.fred_dataset import FREDDataset
from src.data.fred_datamodule import FREDDataModule


def example_basic_usage():
    """Example: Basic dataset usage."""
    print("=" * 80)
    print("Example 1: Basic Dataset Usage")
    print("=" * 80)
    
    dataset = FREDDataset(
        data_root="data/raw",
        num_bins=5,
        window_duration_ms=10.0,
        normalization='zscore'
    )
    
    print(f"\nDataset contains {len(dataset)} samples")
    
    if len(dataset) > 0:
        print("\nLoading first sample...")
        voxel, target = dataset[0]
        
        print(f"Voxel grid shape: {voxel.shape}")
        print(f"Voxel dtype: {voxel.dtype}")
        print(f"Target bbox: {target['bbox']}")
        print(f"Target class: {target['class_id']}")
        print(f"Image size: {target['width']}x{target['height']}")
        
        print("\nIterating through first 3 samples:")
        for i in range(min(3, len(dataset))):
            voxel, target = dataset[i]
            print(f"  Sample {i}: voxel {voxel.shape}, bbox {target['bbox']}")


def example_dataloader_usage():
    """Example: Using with PyTorch DataLoader."""
    print("\n" + "=" * 80)
    print("Example 2: DataLoader Usage")
    print("=" * 80)
    
    dataset = FREDDataset(
        data_root="data/raw",
        num_bins=5,
        window_duration_ms=10.0,
        normalization='zscore'
    )
    
    if len(dataset) == 0:
        print("No samples found. Please add data to data/raw/")
        return
    
    # Custom collate function to handle dict targets
    def collate_fn(batch):
        voxels = torch.stack([item[0] for item in batch])
        targets = [item[1] for item in batch]
        return voxels, targets
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn  # Important: use custom collate for dict targets
    )
    
    print(f"\nDataLoader with batch_size=2")
    print(f"Number of batches: {len(dataloader)}")
    
    print("\nLoading first batch:")
    for batch_idx, (voxels, targets) in enumerate(dataloader):
        print(f"\nBatch {batch_idx}:")
        print(f"  Voxels shape: {voxels.shape}")
        print(f"  Batch size: {len(targets)}")
        
        for i in range(len(targets)):
            print(f"  Sample {i}: bbox {targets[i]['bbox']}, class {targets[i]['class_id']}")
        
        if batch_idx == 0:
            break


def example_datamodule_usage():
    """Example: Using PyTorch Lightning DataModule."""
    print("\n" + "=" * 80)
    print("Example 3: PyTorch Lightning DataModule")
    print("=" * 80)
    
    datamodule = FREDDataModule(
        data_root="data/raw",
        batch_size=4,
        num_workers=0,
        num_bins=5,
        window_duration_ms=10.0,
        normalization='zscore',
        train_split=0.7,
        val_split=0.2,
        test_split=0.1
    )
    
    datamodule.setup()
    
    print(f"\nTrain dataset: {len(datamodule.train_dataset)} samples")
    print(f"Val dataset: {len(datamodule.val_dataset)} samples")
    print(f"Test dataset: {len(datamodule.test_dataset)} samples")
    
    if len(datamodule.train_dataset) > 0:
        train_loader = datamodule.train_dataloader()
        print(f"\nTrain loader: {len(train_loader)} batches")
        
        print("\nLoading first training batch:")
        for voxels, targets in train_loader:
            print(f"  Voxels shape: {voxels.shape}")
            print(f"  Batch size: {len(targets)}")
            break


def example_inspect_samples():
    """Example: Inspect what samples were loaded."""
    print("\n" + "=" * 80)
    print("Example 4: Inspect Loaded Samples")
    print("=" * 80)
    
    dataset = FREDDataset(
        data_root="data/raw",
        num_bins=5,
        window_duration_ms=10.0,
        normalization='zscore'
    )
    
    print(f"\nFound {len(dataset.samples)} samples:")
    
    for i, sample in enumerate(dataset.samples):
        print(f"\nSample {i}: {sample['sample_name']}")
        print(f"  DAT: {sample['dat_path']}")
        print(f"  RAW: {sample['raw_path']}")
        print(f"  Annotations: {len(sample['yolo_annotations'])} files")
        if sample['yolo_annotations']:
            print(f"    {sample['yolo_annotations'][0]}")


if __name__ == "__main__":
    print("\nFRED Dataset Usage Examples")
    print("Expected directory structure:")
    print("  data/raw/")
    print("    sample_01/")
    print("      Event/")
    print("        events.dat")
    print("        events.raw")
    print("      Event_YOLO/")
    print("        *.txt")
    print("    sample_02/")
    print("      ...\n")
    
    example_inspect_samples()
    example_basic_usage()
    example_dataloader_usage()
    example_datamodule_usage()
    
    print("\n" + "=" * 80)
    print("Examples completed!")
    print("=" * 80)
