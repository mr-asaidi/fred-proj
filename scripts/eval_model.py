"""
Fixed evaluation script for trained CenterNet model.

Usage:
    python scripts/eval_model.py --checkpoint checkpoints/last-v2.ckpt
"""

import argparse
import torch
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

import yaml
from src.data.fred_dataset import FREDDataset
from src.models.centernet.centernet_small import CenterNetSmall
from src.models.centernet.decoder import CenterNetDecoder
from src.utils.box_utils import bbox_iou
import numpy as np


def evaluate_model(checkpoint_path: str, data_root: str, batch_size: int = 1):
    """
    Evaluate trained model on test set.
    
    Args:
        checkpoint_path: Path to model checkpoint
        data_root: Path to data root
        batch_size: Batch size for evaluation
    """
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    print(f"\nLoading checkpoint: {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Load config
    with open('configs/train.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print("✓ Checkpoint loaded")
    
    # Create model
    model = CenterNetSmall(
        input_channels=config['model']['input_channels'],
        num_classes=config['model']['num_classes'],
        backbone_type=config['model']['backbone'],
        output_stride=config['model']['output_stride']
    )
    
    # Load weights
    # Handle different checkpoint formats
    if 'state_dict' in checkpoint:
        # PyTorch Lightning format
        state_dict = checkpoint['state_dict']
        # Remove 'model.' prefix if present
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('model.'):
                new_key = key[6:]  # Remove 'model.' prefix
                new_state_dict[new_key] = value
        model.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(checkpoint)
    
    print("✓ Model weights loaded")
    
    # Set device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print("✓ Using GPU")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("✓ Using Apple Silicon (MPS)")
    else:
        device = torch.device('cpu')
        print("✓ Using CPU")
    
    model = model.to(device)
    model.eval()
    
    # Create decoder
    decoder = CenterNetDecoder(
        max_objects=10,
        score_threshold=0.3,
        nms_kernel=3
    )
    
    print(f"\nLoading test dataset from {data_root}...")
    dataset = FREDDataset(
        data_root=data_root,
        num_bins=config['data']['temporal_bins'],
        window_duration_ms=config['data']['window_duration_ms'],
        normalization='zscore'
    )
    
    print(f"✓ Dataset loaded: {len(dataset)} samples")
    
    if len(dataset) == 0:
        print("\n✗ No samples found in dataset!")
        return
    
    # Custom collate function
    def collate_fn(batch):
        voxels = torch.stack([item[0] for item in batch])
        targets = [item[1] for item in batch]
        return voxels, targets
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    
    print(f"\nEvaluating on {len(dataset)} samples...")
    print("=" * 60)
    
    all_ious = []
    center_errors = []
    size_errors = []
    detections_made = 0
    
    with torch.no_grad():
        for batch_idx, (voxels, targets) in enumerate(dataloader):
            voxels = voxels.to(device)
            
            # Forward pass
            outputs = model(voxels)
            
            # Decode predictions
            detections = decoder.decode(outputs, config['model']['output_stride'])
            
            # Evaluate each sample in batch
            for i, det in enumerate(detections):
                gt_bbox = targets[i]['bbox'].cpu().numpy()
                width = targets[i]['width']
                height = targets[i]['height']
                
                if len(det['boxes']) > 0:
                    detections_made += 1
                    pred_bbox = det['boxes'][0].cpu().numpy()
                    pred_score = det['scores'][0].cpu().item()
                    
                    # Normalize prediction to [0, 1]
                    pred_norm = pred_bbox.copy()
                    pred_norm[0] /= width
                    pred_norm[1] /= height
                    pred_norm[2] /= width
                    pred_norm[3] /= height
                    
                    # Calculate metrics if ground truth exists
                    if gt_bbox.sum() > 0:
                        iou = bbox_iou(pred_norm, gt_bbox, format='cxcywh')
                        all_ious.append(iou)
                        
                        center_error = np.sqrt((pred_norm[0] - gt_bbox[0])**2 + 
                                             (pred_norm[1] - gt_bbox[1])**2)
                        center_errors.append(center_error)
                        
                        size_error = np.abs(pred_norm[2:4] - gt_bbox[2:4]).mean()
                        size_errors.append(size_error)
                        
                        print(f"\nSample {batch_idx + 1}:")
                        print(f"  Predicted: center=({pred_norm[0]:.3f}, {pred_norm[1]:.3f}), "
                              f"size=({pred_norm[2]:.3f}, {pred_norm[3]:.3f}), score={pred_score:.3f}")
                        print(f"  Ground truth: center=({gt_bbox[0]:.3f}, {gt_bbox[1]:.3f}), "
                              f"size=({gt_bbox[2]:.3f}, {gt_bbox[3]:.3f})")
                        print(f"  IoU: {iou:.4f}")
                        print(f"  Center error: {center_error:.4f}")
                else:
                    print(f"\nSample {batch_idx + 1}: No detection (score too low)")
            
            if (batch_idx + 1) % 10 == 0:
                print(f"\nProcessed {batch_idx + 1}/{len(dataloader)} batches...")
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    print(f"\nTotal samples: {len(dataset)}")
    print(f"Detections made: {detections_made} ({detections_made/len(dataset)*100:.1f}%)")
    
    if all_ious:
        print(f"\n📊 IoU Metrics:")
        print(f"  Mean IoU: {np.mean(all_ious):.4f}")
        print(f"  Median IoU: {np.median(all_ious):.4f}")
        print(f"  Min IoU: {np.min(all_ious):.4f}")
        print(f"  Max IoU: {np.max(all_ious):.4f}")
        print(f"  IoU > 0.5: {(np.array(all_ious) > 0.5).sum()} samples ({(np.array(all_ious) > 0.5).mean() * 100:.1f}%)")
        print(f"  IoU > 0.75: {(np.array(all_ious) > 0.75).sum()} samples ({(np.array(all_ious) > 0.75).mean() * 100:.1f}%)")
        
        print(f"\n📍 Position Metrics:")
        print(f"  Mean center error: {np.mean(center_errors):.4f}")
        print(f"  Median center error: {np.median(center_errors):.4f}")
        
        print(f"\n📏 Size Metrics:")
        print(f"  Mean size error: {np.mean(size_errors):.4f}")
        print(f"  Median size error: {np.median(size_errors):.4f}")
    else:
        print("\n⚠ No valid detections with ground truth to evaluate!")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CenterNet model")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--data_root", type=str, default="data/raw",
                       help="Path to data root")
    parser.add_argument("--batch_size", type=int, default=1,
                       help="Batch size")
    
    args = parser.parse_args()
    
    evaluate_model(args.checkpoint, args.data_root, args.batch_size)
