"""
Train CenterNet on preprocessed .pkl dataset.

Usage:
    python scripts/train_preprocessed.py --epochs 50 --batch_size 16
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

from src.data.preprocessed_dataset import PreprocessedDataModule
from src.training.train_centernet import CenterNetLightningModule


def main(args):
    """Train on preprocessed dataset."""
    
    print("=" * 60)
    print("TRAINING ON PREPROCESSED DATASET")
    print("=" * 60)
    
    # Load config
    with open('configs/train.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Override settings
    if args.epochs:
        config['training']['max_epochs'] = args.epochs
    if args.batch_size:
        config['data']['batch_size'] = args.batch_size
    if args.lr:
        config['training']['learning_rate'] = args.lr
    
    print(f"\nConfiguration:")
    print(f"  Data: {args.pkl_dir}")
    print(f"  Epochs: {config['training']['max_epochs']}")
    print(f"  Batch size: {config['data']['batch_size']}")
    print(f"  Learning rate: {config['training']['learning_rate']}")
    
    # Setup data
    print("\nLoading preprocessed dataset...")
    datamodule = PreprocessedDataModule(
        pkl_dir=args.pkl_dir,
        batch_size=config['data']['batch_size'],
        num_workers=args.num_workers,
        train_split=0.8,
        val_split=0.1,
        test_split=0.1
    )
    
    datamodule.setup()
    
    n_train = len(datamodule.train_dataset)
    n_val = len(datamodule.val_dataset)
    n_test = len(datamodule.test_dataset)
    
    if n_train == 0:
        print("\n✗ No training samples!")
        return
    
    # Create model
    print(f"\nCreating model...")
    model = CenterNetLightningModule(config)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model ready ({total_params:,} parameters)")
    
    # Determine metric to monitor
    monitor_metric = 'val_loss' if n_val > 0 else 'train_loss'
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints',
        filename='preprocessed-{epoch:02d}-{' + monitor_metric + ':.4f}',
        monitor=monitor_metric,
        mode='min',
        save_top_k=3,
        save_last=True,
        verbose=True
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    callbacks = [checkpoint_callback, lr_monitor]
    
    if n_val > 0 and args.early_stopping:
        early_stop = EarlyStopping(
            monitor=monitor_metric,
            patience=args.patience,
            mode='min',
            verbose=True
        )
        callbacks.append(early_stop)
    
    # Device
    if torch.cuda.is_available():
        accelerator = 'gpu'
        device_name = torch.cuda.get_device_name(0)
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        accelerator = 'mps'
        device_name = 'Apple Silicon'
    else:
        accelerator = 'cpu'
        device_name = 'CPU'
    
    print(f"\n✓ Using {device_name}")
    
    # Logger
    logger = TensorBoardLogger(
        save_dir='logs',
        name='preprocessed_training',
        version=None
    )
    
    # Trainer
    steps_per_epoch = max(1, n_train // config['data']['batch_size'])
    
    trainer = pl.Trainer(
        max_epochs=config['training']['max_epochs'],
        callbacks=callbacks,
        logger=logger,
        accelerator=accelerator,
        devices=1,
        log_every_n_steps=max(1, steps_per_epoch // 10),
        enable_progress_bar=True,
        gradient_clip_val=config['training']['gradient_clip']
    )
    
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    print(f"\nSteps per epoch: {steps_per_epoch}")
    print(f"Total steps: {steps_per_epoch * config['training']['max_epochs']}")
    print(f"\nMonitor with: tensorboard --logdir logs/preprocessed_training\n")
    
    # Train
    try:
        trainer.fit(model, datamodule)
        
        print("\n" + "=" * 60)
        print("✓ TRAINING COMPLETED!")
        print("=" * 60)
        
        print(f"\nBest checkpoint: {checkpoint_callback.best_model_path}")
        print(f"Last checkpoint: {checkpoint_callback.last_model_path}")
        
        print("\n" + "=" * 60)
        print("NEXT STEPS")
        print("=" * 60)
        
        print(f"\n1. Evaluate:")
        print(f"   python scripts/eval_model.py --checkpoint {checkpoint_callback.best_model_path}")
        
        print(f"\n2. Export to ONNX:")
        print(f"   python scripts/export_onnx.py --checkpoint {checkpoint_callback.best_model_path}")
        
        print("\n" + "=" * 60)
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted. Last checkpoint saved.")
        
    except Exception as e:
        print(f"\n✗ Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--pkl_dir", type=str, default="data/processed/windowed",
                       help="Directory with .pkl files")
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=None,
                       help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Data loading workers")
    parser.add_argument("--early_stopping", action='store_true',
                       help="Enable early stopping")
    parser.add_argument("--patience", type=int, default=15,
                       help="Early stopping patience")
    
    args = parser.parse_args()
    main(args)
