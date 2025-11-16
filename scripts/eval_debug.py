"""
Debug evaluation - shows all predictions regardless of score.

Usage:
    python scripts/eval_debug.py --checkpoint checkpoints/last-v2.ckpt
"""

import argparse
import torch
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

import yaml
from src.data.fred_dataset import FREDDataset
from src.models.centernet.centernet_small import CenterNetSmall
import numpy as np


def debug_model(checkpoint_path: str, data_root: str):
    """Debug model predictions."""
    
    print("=" * 60)
    print("MODEL DEBUG - SHOWING ALL PREDICTIONS")
    print("=" * 60)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Load config
    with open('configs/train.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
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
    
    # Set device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    model = model.to(device)
    model.eval()
    
    print(f"✓ Model loaded on {device}")
    
    # Load dataset
    dataset = FREDDataset(
        data_root=data_root,
        num_bins=config['data']['temporal_bins'],
        window_duration_ms=config['data']['window_duration_ms'],
        normalization='zscore'
    )
    
    print(f"✓ Dataset: {len(dataset)} samples\n")
    
    with torch.no_grad():
        for idx in range(len(dataset)):
            voxel, target = dataset[idx]
            voxel = voxel.unsqueeze(0).to(device)  # Add batch dimension
            
            # Forward pass
            outputs = model(voxel)
            
            # Get raw outputs
            heatmap = outputs['heatmap'][0, 0].cpu().numpy()  # (H, W)
            wh = outputs['wh'][0].cpu().numpy()  # (2, H, W)
            offset = outputs['offset'][0].cpu().numpy()  # (2, H, W)
            
            print(f"Sample {idx + 1}:")
            print(f"  Input shape: {voxel.shape}")
            print(f"  Heatmap shape: {heatmap.shape}")
            print(f"  Heatmap range: [{heatmap.min():.6f}, {heatmap.max():.6f}]")
            print(f"  Heatmap mean: {heatmap.mean():.6f}")
            print(f"  Max score: {heatmap.max():.6f} at position {np.unravel_index(heatmap.argmax(), heatmap.shape)}")
            
            # Find top 5 predictions
            flat_indices = np.argsort(heatmap.flatten())[::-1][:5]
            top_positions = [np.unravel_index(idx, heatmap.shape) for idx in flat_indices]
            top_scores = [heatmap[pos] for pos in top_positions]
            
            print(f"\n  Top 5 predictions:")
            for i, (pos, score) in enumerate(zip(top_positions, top_scores)):
                y, x = pos
                w = wh[0, y, x]
                h = wh[1, y, x]
                ox = offset[0, y, x]
                oy = offset[1, y, x]
                
                # Convert to image coordinates
                output_stride = config['model']['output_stride']
                img_x = (x + ox) * output_stride
                img_y = (y + oy) * output_stride
                
                print(f"    {i+1}. Score: {score:.6f} | Pos: ({y}, {x}) | "
                      f"Image: ({img_x:.1f}, {img_y:.1f}) | Size: ({w:.1f}, {h:.1f})")
            
            # Ground truth
            gt_bbox = target['bbox'].cpu().numpy()
            width = target['width']
            height = target['height']
            
            if gt_bbox.sum() > 0:
                print(f"\n  Ground Truth:")
                print(f"    Center: ({gt_bbox[0] * width:.1f}, {gt_bbox[1] * height:.1f})")
                print(f"    Size: ({gt_bbox[2] * width:.1f}, {gt_bbox[3] * height:.1f})")
            else:
                print(f"\n  Ground Truth: No annotation")
            
            print("\n" + "-" * 60 + "\n")
    
    print("=" * 60)
    print("RECOMMENDATIONS:")
    print("=" * 60)
    
    print("\n1. If max scores are very low (< 0.01):")
    print("   - Model may need more training")
    print("   - Try training with more data")
    print("   - Try different learning rate")
    
    print("\n2. If max scores are moderate (0.01 - 0.3):")
    print("   - Lower the score threshold when evaluating")
    print("   - Use: python scripts/eval_with_threshold.py --threshold 0.05")
    
    print("\n3. If max scores are high (> 0.3):")
    print("   - Model is working well")
    print("   - Standard evaluation should work")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="data/raw")
    
    args = parser.parse_args()
    debug_model(args.checkpoint, args.data_root)
