"""
Evaluation with adjustable threshold.

Usage:
    python scripts/eval_with_threshold.py --checkpoint checkpoints/last-v2.ckpt --threshold 0.05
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


def evaluate_model(checkpoint_path: str, data_root: str, threshold: float = 0.05):
    """Evaluate with custom threshold."""
    
    print("=" * 60)
    print(f"EVALUATION WITH THRESHOLD = {threshold}")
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
    
    # Create decoder with custom threshold
    decoder = CenterNetDecoder(
        max_objects=10,
        score_threshold=threshold,
        nms_kernel=3
    )
    
    # Load dataset
    dataset = FREDDataset(
        data_root=data_root,
        num_bins=config['data']['temporal_bins'],
        window_duration_ms=config['data']['window_duration_ms'],
        normalization='zscore'
    )
    
    print(f"✓ Dataset: {len(dataset)} samples\n")
    print("=" * 60)
    
    all_ious = []
    center_errors = []
    detections_made = 0
    
    with torch.no_grad():
        for idx in range(len(dataset)):
            voxel, target = dataset[idx]
            voxel = voxel.unsqueeze(0).to(device)
            
            # Forward pass
            outputs = model(voxel)
            
            # Decode
            detections = decoder.decode(outputs, config['model']['output_stride'])
            det = detections[0]
            
            gt_bbox = target['bbox'].cpu().numpy()
            width = target['width']
            height = target['height']
            
            print(f"\nSample {idx + 1}:")
            
            if len(det['boxes']) > 0:
                detections_made += 1
                
                for i, (box, score) in enumerate(zip(det['boxes'], det['scores'])):
                    pred_bbox = box.cpu().numpy()
                    pred_score = score.cpu().item()
                    
                    # Normalize to [0, 1]
                    pred_norm = pred_bbox.copy()
                    pred_norm[0] /= width
                    pred_norm[1] /= height
                    pred_norm[2] /= width
                    pred_norm[3] /= height
                    
                    print(f"  Detection {i+1}:")
                    print(f"    Score: {pred_score:.4f}")
                    print(f"    Center: ({pred_bbox[0]:.1f}, {pred_bbox[1]:.1f}) px")
                    print(f"    Size: ({pred_bbox[2]:.1f}, {pred_bbox[3]:.1f}) px")
                    
                    if gt_bbox.sum() > 0:
                        gt_center_px = (gt_bbox[0] * width, gt_bbox[1] * height)
                        gt_size_px = (gt_bbox[2] * width, gt_bbox[3] * height)
                        
                        iou = bbox_iou(pred_norm, gt_bbox, format='cxcywh')
                        all_ious.append(iou)
                        
                        center_error = np.sqrt((pred_bbox[0] - gt_center_px[0])**2 + 
                                             (pred_bbox[1] - gt_center_px[1])**2)
                        center_errors.append(center_error)
                        
                        print(f"    Ground Truth:")
                        print(f"      Center: ({gt_center_px[0]:.1f}, {gt_center_px[1]:.1f}) px")
                        print(f"      Size: ({gt_size_px[0]:.1f}, {gt_size_px[1]:.1f}) px")
                        print(f"    Metrics:")
                        print(f"      IoU: {iou:.4f}")
                        print(f"      Center error: {center_error:.1f} px")
            else:
                print(f"  No detection (all scores < {threshold})")
    
    # Summary
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    print(f"\nTotal samples: {len(dataset)}")
    print(f"Detections made: {detections_made}/{len(dataset)} ({detections_made/len(dataset)*100:.1f}%)")
    
    if all_ious:
        print(f"\n📊 Detection Quality:")
        print(f"  Mean IoU: {np.mean(all_ious):.4f}")
        print(f"  Mean center error: {np.mean(center_errors):.1f} pixels")
        print(f"  IoU > 0.5: {(np.array(all_ious) > 0.5).sum()}/{len(all_ious)}")
    else:
        print("\n⚠ No detections with ground truth")
    
    print("\n" + "=" * 60)
    print("DIAGNOSIS:")
    print("=" * 60)
    
    if detections_made == 0:
        print("\n❌ No detections - threshold too high")
        print(f"   Try: --threshold {threshold/2:.3f}")
    elif all_ious and np.mean(all_ious) < 0.3:
        print("\n⚠ Poor IoU - Model needs more training data")
        print("   Recommendations:")
        print("   1. Add more samples to data/raw/")
        print("   2. Train for more epochs")
        print("   3. Use data augmentation")
    else:
        print("\n✅ Model is working!")
    
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="data/raw")
    parser.add_argument("--threshold", type=float, default=0.05,
                       help="Detection score threshold (default: 0.05)")
    
    args = parser.parse_args()
    evaluate_model(args.checkpoint, args.data_root, args.threshold)
