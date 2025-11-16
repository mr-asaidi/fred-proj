"""
Full dataset training script with proper configuration.

Usage:
    python scripts/train_full.py [--epochs EPOCHS] [--batch_size BS]
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse
import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

from src.data.fred_datamodule import FREDDataModule
from src.training.train_centernet import CenterNetLightningModule


def main(args):
    """Train with full dataset."""
    
    print("=" * 60)
    print("TRAINING WITH FULL DATASET")
    print("=" * 60)
    
    # Load config
    with open('configs/train.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"\n✓ Config loaded")
    
    # Override with command line args if provided
    if args.epochs:
        config['training']['max_epochs'] = args.epochs
    if args.batch_size:
        config['data']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    
    # Set num_workers based on system
    import multiprocessing
    max_workers = multiprocessing.cpu_count()
    config['data']['num_workers'] = min(args.num_workers, max_workers - 1)
    
    print(f"\nTraining Configuration:")
    print(f"  Epochs: {config['training']['max_epochs']}")
    print(f"  Batch size: {config['data']['batch_size']}")
    print(f"  Learning rate: {config['training']['learning_rate']}")
    print(f"  Num workers: {config['data']['num_workers']}")
    print(f"  Temporal bins: {config['data']['temporal_bins']}")
    print(f"  Window duration: {config['data']['window_duration_ms']} ms")
    
    # Setup data
    print("\nSetting up dataset...")
    datamodule = FREDDataModule(
        data_root=config['paths']['data_root'],
        batch_size=config['data']['batch_size'],
        num_workers=config['data']['num_workers'],
        num_bins=config['data']['temporal_bins'],
        window_duration_ms=config['data']['window_duration_ms'],
        train_split=config['data']['train_split'],
        val_split=config['data']['val_split'],
        test_split=config['data']['test_split']
    )
    
    datamodule.setup()
    
    n_train = len(datamodule.train_dataset)
    n_val = len(datamodule.val_dataset)
    n_test = len(datamodule.test_dataset)
    
    print(f"\nDataset splits:")
    print(f"  Train: {n_train} samples")
    print(f"  Val:   {n_val} samples")
    print(f"  Test:  {n_test} samples")
    print(f"  Total: {n_train + n_val + n_test} samples")
    
    if n_train == 0:
        print("\n✗ No training samples found!")
        print("  Please add FRED dataset to data/raw/sample_XX/Event/")
        return
    
    # Determine monitoring metric
    if n_val == 0:
        print("\n⚠ WARNING: No validation samples!")
        print("  Using train_loss for checkpointing")
        monitor_metric = 'train_loss'
        check_val = False
    else:
        monitor_metric = 'val_loss'
        check_val = True
    
    # Calculate steps
    steps_per_epoch = n_train // config['data']['batch_size']
    total_steps = steps_per_epoch * config['training']['max_epochs']
    
    print(f"\nTraining info:")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Total steps: {total_steps}")
    print(f"  Monitoring: {monitor_metric}")
    
    # Create model
    print(f"\nCreating model...")
    model = CenterNetLightningModule(config)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✓ Model created")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params * 4 / (1024**2):.1f} MB")
    
    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=config['paths']['checkpoint_dir'],
        filename='centernet-{epoch:02d}-{' + monitor_metric + ':.4f}',
        monitor=monitor_metric,
        mode='min',
        save_top_k=3,
        save_last=True,
        verbose=True,
        every_n_epochs=1
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    callbacks = [checkpoint_callback, lr_monitor]
    
    # Add early stopping if we have validation data
    if check_val and args.early_stopping:
        early_stop = EarlyStopping(
            monitor=monitor_metric,
            patience=args.patience,
            mode='min',
            verbose=True
        )
        callbacks.append(early_stop)
        print(f"  Early stopping: patience={args.patience}")
    
    # Determine device
    if torch.cuda.is_available():
        accelerator = 'gpu'
        print(f"\n✓ Using GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        accelerator = 'mps'
        print(f"\n✓ Using Apple Silicon GPU (MPS)")
    else:
        accelerator = 'cpu'
        print(f"\n✓ Using CPU")
    
    # Setup logger
    logger = TensorBoardLogger(
        save_dir=config['paths']['log_dir'],
        name=config['experiment_name'],
        version=None,
        default_hp_metric=False
    )
    
    print(f"\nOutput directories:")
    print(f"  Checkpoints: {config['paths']['checkpoint_dir']}")
    print(f"  Logs: {config['paths']['log_dir']}/{config['experiment_name']}")
    
    # Create trainer
    trainer = pl.Trainer(
        max_epochs=config['training']['max_epochs'],
        callbacks=callbacks,
        logger=logger,
        accelerator=accelerator,
        devices=1,
        log_every_n_steps=max(1, steps_per_epoch // 10),  # Log ~10 times per epoch
        enable_progress_bar=True,
        enable_model_summary=True,
        gradient_clip_val=config['training']['gradient_clip'],
        # Validation settings
        check_val_every_n_epoch=1 if check_val else 999999,
        limit_val_batches=None if check_val else 0,
    )
    
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    print("\nPress Ctrl+C to stop training early (checkpoints will be saved)")
    print("\nTo monitor training in real-time:")
    print(f"  tensorboard --logdir {config['paths']['log_dir']}")
    print("  Then open: http://localhost:6006\n")
    
    # Train
    try:
        trainer.fit(model, datamodule)
        
        print("\n" + "=" * 60)
        print("✓ TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        print(f"\nBest checkpoint:")
        print(f"  {checkpoint_callback.best_model_path}")
        print(f"\nLast checkpoint:")
        print(f"  {checkpoint_callback.last_model_path}")
        
        # List all checkpoints
        import os
        ckpts = sorted([f for f in os.listdir(config['paths']['checkpoint_dir']) 
                       if f.endswith('.ckpt')])
        if ckpts:
            print(f"\nAll checkpoints ({len(ckpts)}):")
            for ckpt in ckpts[-5:]:  # Show last 5
                size = os.path.getsize(f"{config['paths']['checkpoint_dir']}/{ckpt}") / (1024 * 1024)
                print(f"  - {ckpt} ({size:.1f} MB)")
        
        print(f"\n" + "=" * 60)
        print("NEXT STEPS")
        print("=" * 60)
        
        print(f"\n1. Evaluate on test set:")
        print(f"   python src/training/eval.py \\")
        print(f"     --checkpoint {checkpoint_callback.best_model_path}")
        
        print(f"\n2. Export to ONNX:")
        print(f"   python scripts/export_onnx.py \\")
        print(f"     --checkpoint {checkpoint_callback.best_model_path}")
        
        print(f"\n3. Benchmark inference:")
        print(f"   python scripts/benchmark_inference.py \\")
        print(f"     --checkpoint {checkpoint_callback.best_model_path}")
        
        print("\n" + "=" * 60)
        
    except KeyboardInterrupt:
        print("\n\n" + "=" * 60)
        print("TRAINING INTERRUPTED")
        print("=" * 60)
        print(f"\nPartial checkpoints saved to: {config['paths']['checkpoint_dir']}")
        if checkpoint_callback.last_model_path:
            print(f"Last checkpoint: {checkpoint_callback.last_model_path}")
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("✗ TRAINING FAILED")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        
        if checkpoint_callback.last_model_path:
            print(f"\nPartial checkpoint may exist: {checkpoint_callback.last_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CenterNet on full FRED dataset")
    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=None,
                       help="Number of epochs (default: from config)")
    parser.add_argument("--batch_size", type=int, default=None,
                       help="Batch size (default: from config)")
    parser.add_argument("--lr", type=float, default=None,
                       help="Learning rate (default: from config)")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loading workers (default: 4)")
    
    # Early stopping
    parser.add_argument("--early_stopping", action='store_true',
                       help="Enable early stopping")
    parser.add_argument("--patience", type=int, default=20,
                       help="Early stopping patience (default: 20)")
    
    args = parser.parse_args()
    
    main(args)
