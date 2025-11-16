"""
Benchmark inference speed of the model.

Usage:
    python scripts/benchmark_inference.py --checkpoint checkpoints/best.ckpt
"""

import argparse
import torch
import time
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.training.train_centernet import CenterNetLightningModule


def benchmark_inference(checkpoint_path: str,
                       input_shape: tuple = (1, 5, 480, 640),
                       num_iterations: int = 100,
                       warmup: int = 10):
    """
    Benchmark model inference speed.
    
    Args:
        checkpoint_path: Path to model checkpoint
        input_shape: Input shape (B, C, H, W)
        num_iterations: Number of inference iterations
        warmup: Number of warmup iterations
    """
    print(f"Loading model from {checkpoint_path}...")
    model = CenterNetLightningModule.load_from_checkpoint(checkpoint_path)
    model.eval()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"Device: {device}")
    print(f"Input shape: {input_shape}")
    print(f"Warmup iterations: {warmup}")
    print(f"Benchmark iterations: {num_iterations}\n")
    
    dummy_input = torch.randn(input_shape).to(device)
    
    print("Warming up...")
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    print("Benchmarking...")
    times = []
    
    with torch.no_grad():
        for _ in range(num_iterations):
            start = time.time()
            _ = model(dummy_input)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            end = time.time()
            times.append(end - start)
    
    times = np.array(times) * 1000
    
    print("\n" + "=" * 60)
    print("Benchmark Results")
    print("=" * 60)
    print(f"Mean inference time: {np.mean(times):.2f} ms")
    print(f"Std inference time: {np.std(times):.2f} ms")
    print(f"Min inference time: {np.min(times):.2f} ms")
    print(f"Max inference time: {np.max(times):.2f} ms")
    print(f"Median inference time: {np.median(times):.2f} ms")
    print(f"\nThroughput: {1000 / np.mean(times):.2f} FPS")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark inference speed")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--batch_size", type=int, default=1,
                       help="Batch size")
    parser.add_argument("--height", type=int, default=480,
                       help="Input height")
    parser.add_argument("--width", type=int, default=640,
                       help="Input width")
    parser.add_argument("--channels", type=int, default=5,
                       help="Number of input channels")
    parser.add_argument("--iterations", type=int, default=100,
                       help="Number of benchmark iterations")
    parser.add_argument("--warmup", type=int, default=10,
                       help="Number of warmup iterations")
    
    args = parser.parse_args()
    
    input_shape = (args.batch_size, args.channels, args.height, args.width)
    
    benchmark_inference(
        checkpoint_path=args.checkpoint,
        input_shape=input_shape,
        num_iterations=args.iterations,
        warmup=args.warmup
    )
