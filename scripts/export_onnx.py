"""
Export trained model to ONNX format for deployment.

Usage:
    python scripts/export_onnx.py --checkpoint checkpoints/best.ckpt --output model.onnx
"""

import argparse
import torch
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.training.train_centernet import CenterNetLightningModule


def export_to_onnx(checkpoint_path: str, 
                   output_path: str,
                   input_shape: tuple = (1, 5, 480, 640)):
    """
    Export model to ONNX format.
    
    Args:
        checkpoint_path: Path to model checkpoint
        output_path: Output path for ONNX model
        input_shape: Input shape (B, C, H, W)
    """
    print(f"Loading model from {checkpoint_path}...")
    model = CenterNetLightningModule.load_from_checkpoint(checkpoint_path)
    model.eval()
    
    dummy_input = torch.randn(input_shape)
    
    print(f"Exporting to ONNX format...")
    torch.onnx.export(
        model.model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['heatmap', 'wh', 'offset'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'heatmap': {0: 'batch_size'},
            'wh': {0: 'batch_size'},
            'offset': {0: 'batch_size'}
        }
    )
    
    print(f"Model exported to {output_path}")
    
    file_size = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"Model size: {file_size:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--output", type=str, default="model.onnx",
                       help="Output path for ONNX model")
    parser.add_argument("--height", type=int, default=480,
                       help="Input height")
    parser.add_argument("--width", type=int, default=640,
                       help="Input width")
    parser.add_argument("--channels", type=int, default=5,
                       help="Number of input channels")
    
    args = parser.parse_args()
    
    input_shape = (1, args.channels, args.height, args.width)
    
    export_to_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        input_shape=input_shape
    )
