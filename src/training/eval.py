"""
Evaluation script for CenterNet model.

Usage:
    python src/training/eval.py --checkpoint checkpoints/best.ckpt --data_root data/raw
"""

import argparse
import torch
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data.fred_dataset import FREDDataset
from src.training.train_centernet import CenterNetLightningModule
from src.utils.box_utils import bbox_iou
import numpy as np


def evaluate_model(checkpoint_path: str, data_root: str, batch_size: int = 8):
    """
    Evaluate trained model on test set.
    
    Args:
        checkpoint_path: Path to model checkpoint
        data_root: Path to data root
        batch_size: Batch size for evaluation
    """
    print(f"Loading model from {checkpoint_path}...")
    model = CenterNetLightningModule.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.cuda() if torch.cuda.is_available() else model.cpu()
    
    print(f"Loading test dataset from {data_root}...")
    dataset = FREDDataset(
        data_root=data_root,
        num_bins=5,
        window_duration_ms=10.0,
        normalization='zscore'
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4
    )
    
    print(f"Evaluating on {len(dataset)} samples...")
    
    all_ious = []
    center_errors = []
    size_errors = []
    
    with torch.no_grad():
        for batch_idx, (voxels, targets) in enumerate(dataloader):
            if torch.cuda.is_available():
                voxels = voxels.cuda()
            
            outputs = model(voxels)
            
            detections = model.decoder.decode(outputs, model.output_stride)
            
            for i, det in enumerate(detections):
                gt_bbox = targets[i]['bbox'].numpy()
                
                if len(det['boxes']) > 0:
                    pred_bbox = det['boxes'][0].cpu().numpy()
                    width = targets[i]['width']
                    height = targets[i]['height']
                    
                    pred_norm = pred_bbox.copy()
                    pred_norm[0] /= width
                    pred_norm[1] /= height
                    pred_norm[2] /= width
                    pred_norm[3] /= height
                    
                    if gt_bbox.sum() > 0:
                        iou = bbox_iou(pred_norm, gt_bbox, format='cxcywh')
                        all_ious.append(iou)
                        
                        center_error = np.sqrt((pred_norm[0] - gt_bbox[0])**2 + 
                                             (pred_norm[1] - gt_bbox[1])**2)
                        center_errors.append(center_error)
                        
                        size_error = np.abs(pred_norm[2:4] - gt_bbox[2:4]).mean()
                        size_errors.append(size_error)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {(batch_idx + 1) * batch_size} samples...")
    
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    
    if all_ious:
        print(f"Mean IoU: {np.mean(all_ious):.4f}")
        print(f"Median IoU: {np.median(all_ious):.4f}")
        print(f"IoU > 0.5: {(np.array(all_ious) > 0.5).mean() * 100:.2f}%")
        print(f"IoU > 0.75: {(np.array(all_ious) > 0.75).mean() * 100:.2f}%")
        print(f"\nMean center error: {np.mean(center_errors):.4f}")
        print(f"Mean size error: {np.mean(size_errors):.4f}")
    else:
        print("No valid detections found!")
    
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CenterNet model")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--data_root", type=str, default="data/raw",
                       help="Path to data root")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size")
    
    args = parser.parse_args()
    
    evaluate_model(args.checkpoint, args.data_root, args.batch_size)
