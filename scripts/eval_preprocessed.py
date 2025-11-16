"""
Evaluate model on preprocessed test set.

Usage:
    python scripts/eval_preprocessed.py --checkpoint checkpoints/preprocessed-epoch=18-val_loss=2.0557.ckpt
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse
import torch
import numpy as np
from tqdm import tqdm

from src.data.preprocessed_dataset import PreprocessedDataModule
from src.models.centernet.centernet_small import CenterNetSmall
from src.models.centernet.decoder import CenterNetDecoder
from src.utils.box_utils import bbox_iou
import yaml


def evaluate(checkpoint_path: str, pkl_dir: str, threshold: float = 0.1):
    """Evaluate on preprocessed test set."""
    
    print("=" * 60)
    print("EVALUATING PREPROCESSED MODEL")
    print("=" * 60)
    
    # Load config
    with open('configs/train.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Load checkpoint
    print(f"\nLoading checkpoint: {checkpoint_path}")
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
        score_threshold=threshold,
        nms_kernel=3
    )
    
    # Load test data
    print(f"\nLoading test dataset from {pkl_dir}...")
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
    
    print(f"✓ Test set: {len(datamodule.test_dataset)} samples")
    print(f"  Threshold: {threshold}")
    
    # Evaluate
    print("\n" + "=" * 60)
    print("RUNNING EVALUATION")
    print("=" * 60)
    
    all_ious = []
    center_errors = []
    size_errors = []
    detections_made = 0
    scores = []
    
    with torch.no_grad():
        for batch_idx, (voxels, targets) in enumerate(tqdm(test_loader, desc="Evaluating")):
            voxels = voxels.to(device)
            
            # Forward pass
            outputs = model(voxels)
            
            # Decode
            detections = decoder.decode(outputs, config['model']['output_stride'])
            
            for i, det in enumerate(detections):
                target = targets[i]
                gt_bbox = target['bbox'].cpu().numpy()  # Already normalized [0, 1]
                width = target['width']
                height = target['height']
                
                if len(det['boxes']) > 0:
                    detections_made += 1
                    
                    # Get best detection
                    pred_bbox = det['boxes'][0].cpu().numpy()
                    score = det['scores'][0].cpu().item()
                    scores.append(score)
                    
                    # Normalize prediction
                    pred_norm = pred_bbox.copy()
                    pred_norm[0] /= width
                    pred_norm[1] /= height
                    pred_norm[2] /= width
                    pred_norm[3] /= height
                    
                    # Calculate IoU
                    iou = bbox_iou(pred_norm, gt_bbox, format='cxcywh')
                    all_ious.append(iou)
                    
                    # Center error (in pixels)
                    center_error_px = np.sqrt(
                        ((pred_bbox[0] - gt_bbox[0] * width) ** 2) +
                        ((pred_bbox[1] - gt_bbox[1] * height) ** 2)
                    )
                    center_errors.append(center_error_px)
                    
                    # Size error
                    size_error = np.abs(pred_norm[2:4] - gt_bbox[2:4]).mean()
                    size_errors.append(size_error)
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    total_samples = len(datamodule.test_dataset)
    print(f"\nTest samples: {total_samples}")
    print(f"Detections made: {detections_made}/{total_samples} ({detections_made/total_samples*100:.1f}%)")
    
    if scores:
        print(f"\n📈 Detection Scores:")
        print(f"  Mean score: {np.mean(scores):.4f}")
        print(f"  Median score: {np.median(scores):.4f}")
        print(f"  Min score: {np.min(scores):.4f}")
        print(f"  Max score: {np.max(scores):.4f}")
        print(f"  Scores > 0.3: {(np.array(scores) > 0.3).sum()}/{len(scores)} ({(np.array(scores) > 0.3).mean()*100:.1f}%)")
    
    if all_ious:
        print(f"\n📊 Detection Quality:")
        print(f"  Mean IoU: {np.mean(all_ious):.4f}")
        print(f"  Median IoU: {np.median(all_ious):.4f}")
        print(f"  Min IoU: {np.min(all_ious):.4f}")
        print(f"  Max IoU: {np.max(all_ious):.4f}")
        print(f"  IoU > 0.5: {(np.array(all_ious) > 0.5).sum()}/{len(all_ious)} ({(np.array(all_ious) > 0.5).mean()*100:.1f}%)")
        print(f"  IoU > 0.75: {(np.array(all_ious) > 0.75).sum()}/{len(all_ious)} ({(np.array(all_ious) > 0.75).mean()*100:.1f}%)")
        
        print(f"\n📍 Position Accuracy:")
        print(f"  Mean center error: {np.mean(center_errors):.1f} pixels")
        print(f"  Median center error: {np.median(center_errors):.1f} pixels")
        print(f"  Center error < 10px: {(np.array(center_errors) < 10).sum()}/{len(center_errors)} ({(np.array(center_errors) < 10).mean()*100:.1f}%)")
        print(f"  Center error < 50px: {(np.array(center_errors) < 50).sum()}/{len(center_errors)} ({(np.array(center_errors) < 50).mean()*100:.1f}%)")
        
        print(f"\n📏 Size Accuracy:")
        print(f"  Mean size error: {np.mean(size_errors):.4f} (normalized)")
    else:
        print("\n⚠ No detections made!")
    
    # Comparison to previous training
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    
    print("\nTraining with 1 sample (previous):")
    print("  ✗ Detections: 0% (score < 0.1)")
    print("  ✗ Max score: 0.099")
    print("  ✗ IoU: N/A")
    
    print(f"\nTraining with 283 samples (current):")
    if all_ious:
        print(f"  ✓ Detections: {detections_made/total_samples*100:.1f}%")
        print(f"  ✓ Mean score: {np.mean(scores):.3f}")
        print(f"  ✓ Mean IoU: {np.mean(all_ious):.3f}")
        print(f"  ✓ Mean center error: {np.mean(center_errors):.1f}px")
        
        if np.mean(all_ious) > 0.3:
            print("\n🎉 SIGNIFICANT IMPROVEMENT! Model is learning well!")
        elif np.mean(all_ious) > 0.1:
            print("\n✓ Good improvement! Consider training longer or with more data.")
        else:
            print("\n⚠ Some improvement, but needs more training or data.")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to checkpoint")
    parser.add_argument("--pkl_dir", type=str, default="data/processed/windowed",
                       help="Directory with .pkl files")
    parser.add_argument("--threshold", type=float, default=0.1,
                       help="Detection threshold")
    
    args = parser.parse_args()
    evaluate(args.checkpoint, args.pkl_dir, args.threshold)
