"""
Debug: Check what scores the model is producing.

Usage:
    python scripts/debug_scores.py --checkpoint checkpoints/preprocessed-epoch=18-val_loss=2.0557.ckpt
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse
import torch
import numpy as np

from src.data.preprocessed_dataset import PreprocessedDataModule
from src.models.centernet.centernet_small import CenterNetSmall
import yaml


def debug_scores(checkpoint_path: str, pkl_dir: str):
    """Check raw model outputs."""
    
    print("=" * 60)
    print("DEBUG: MODEL OUTPUT SCORES")
    print("=" * 60)
    
    # Load config
    with open('configs/train.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Create model
    model = CenterNetSmall(
        input_channels=config['model']['input_channels'],
        num_classes=config['model']['num_classes'],
        backbone_type=config['model']['backbone'],
        output_stride=config['model']['output_stride']
    )
    
    # Load weights
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('model.'):
                new_key = key[6:]
                new_state_dict[new_key] = value
        model.load_state_dict(new_state_dict)
    
    # Device
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    model = model.to(device)
    model.eval()
    
    print(f"✓ Model loaded on {device}")
    
    # Load data
    datamodule = PreprocessedDataModule(
        pkl_dir=pkl_dir,
        batch_size=1,
        num_workers=0,
        train_split=0.8,
        val_split=0.1,
        test_split=0.1
    )
    datamodule.setup()
    
    test_loader = datamodule.test_dataloader()
    
    print(f"✓ Test set: {len(datamodule.test_dataset)} samples\n")
    
    # Check first few samples
    with torch.no_grad():
        for batch_idx, (voxels, targets) in enumerate(test_loader):
            if batch_idx >= 5:  # Check first 5 samples
                break
            
            voxels = voxels.to(device)
            
            # Forward pass
            outputs = model(voxels)
            
            # Get raw heatmap
            heatmap = outputs['heatmap'][0, 0].cpu().numpy()
            wh = outputs['wh'][0].cpu().numpy()
            offset = outputs['offset'][0].cpu().numpy()
            
            print(f"Sample {batch_idx + 1}:")
            print(f"  Voxel input range: [{voxels.min().item():.3f}, {voxels.max().item():.3f}]")
            print(f"  Heatmap shape: {heatmap.shape}")
            print(f"  Heatmap range: [{heatmap.min():.6f}, {heatmap.max():.6f}]")
            print(f"  Heatmap mean: {heatmap.mean():.6f}")
            print(f"  Heatmap std: {heatmap.std():.6f}")
            print(f"  Max score: {heatmap.max():.6f}")
            print(f"  Max position: {np.unravel_index(heatmap.argmax(), heatmap.shape)}")
            
            # Count pixels above various thresholds
            print(f"  Pixels > 0.01: {(heatmap > 0.01).sum()}")
            print(f"  Pixels > 0.05: {(heatmap > 0.05).sum()}")
            print(f"  Pixels > 0.1: {(heatmap > 0.1).sum()}")
            print(f"  Pixels > 0.3: {(heatmap > 0.3).sum()}")
            
            # Top 3 scores
            flat = heatmap.flatten()
            top3_indices = np.argsort(flat)[::-1][:3]
            print(f"  Top 3 scores: {[flat[i] for i in top3_indices]}")
            
            # Ground truth
            gt_bbox = targets[0]['bbox'].cpu().numpy()
            print(f"  Ground truth bbox: {gt_bbox}")
            print()
    
    print("=" * 60)
    print("ANALYSIS")
    print("=" * 60)
    
    print("\nPossible issues:")
    print("1. If max scores are very low (< 0.001):")
    print("   → Model is not learning properly")
    print("   → Check training loss - was it decreasing?")
    print()
    print("2. If max scores are moderate (0.001 - 0.1):")
    print("   → Model is learning but needs lower threshold")
    print("   → Try: --threshold 0.01 or 0.001")
    print()
    print("3. If input voxels are all zeros or have no variance:")
    print("   → Data preprocessing issue")
    print()
    print("4. If validation loss was 2.05:")
    print("   → This is relatively low, model should be working")
    print("   → Issue might be with sigmoid activation not applied")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--pkl_dir", type=str, default="data/processed/windowed")
    
    args = parser.parse_args()
    debug_scores(args.checkpoint, args.pkl_dir)
