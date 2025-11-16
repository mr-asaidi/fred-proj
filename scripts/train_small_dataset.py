"""
Training script that works with small datasets and logs properly.

Usage:
    python scripts/train_small_dataset.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger

from src.data.fred_datamodule import FREDDataModule
from src.training.train_centernet import CenterNetLightningModule


def main():
    """Train with small dataset."""
    
    print("=" * 60)
    print("TRAINING WITH SMALL DATASET")
    print("=" * 60)
    
    # Load config
    with open('configs/train.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"\n✓ Config loaded")
    
    # Adjust for small dataset
    config['data']['batch_size'] = 1  # Small batch for limited data
    config['data']['num_workers'] = 0
    config['training']['max_epochs'] = 10  # More epochs with small batches
    
    # Setup data
    print("\nSetting up data...")
    datamodule = FREDDataModule(
        data_root=config['paths']['data_root'],
        batch_size=config['data']['batch_size'],
        num_workers=config['data']['num_workers'],
        num_bins=config['data']['temporal_bins'],
        window_duration_ms=config['data']['window_duration_ms'],
        train_split=0.6,  # Adjusted splits for small dataset
        val_split=0.2,
        test_split=0.2
    )
    
    datamodule.setup()
    
    n_train = len(datamodule.train_dataset)
    n_val = len(datamodule.val_dataset)
    n_test = len(datamodule.test_dataset)
    
    print(f"✓ Train samples: {n_train}")
    print(f"✓ Val samples: {n_val}")
    print(f"✓ Test samples: {n_test}")
    
    if n_train == 0:
        print("\n✗ No training samples found!")
        print("  Please add FRED dataset to data/raw/sample_XX/Event/")
        return
    
    # Warning if no validation data
    if n_val == 0:
        print("\n⚠ WARNING: No validation samples!")
        print("  Checkpointing will use training loss instead of validation loss")
        print("  Consider adding more samples or adjusting train_split")
        monitor_metric = 'train_loss'
    else:
        monitor_metric = 'val_loss'
    
    # Create model
    print(f"\nCreating model...")
    model = CenterNetLightningModule(config)
    print(f"✓ Model created (14M parameters)")
    
    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints',
        filename='centernet-{epoch:02d}-{train_loss:.4f}',
        monitor=monitor_metric,
        mode='min',
        save_top_k=3,
        save_last=True,
        verbose=True,
        every_n_epochs=1
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    # Determine device
    if torch.cuda.is_available():
        accelerator = 'gpu'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        accelerator = 'mps'
    else:
        accelerator = 'cpu'
    
    print(f"\nUsing device: {accelerator}")
    
    # Setup logger
    logger = TensorBoardLogger(
        save_dir='logs',
        name='small_dataset_training',
        version=None,
        default_hp_metric=False
    )
    
    # Create trainer
    print(f"\nStarting training...")
    print(f"  Epochs: {config['training']['max_epochs']}")
    print(f"  Batch size: {config['data']['batch_size']}")
    print(f"  Monitoring: {monitor_metric}")
    print(f"  Checkpoints: checkpoints/")
    print(f"  Logs: logs/small_dataset_training/")
    
    trainer = pl.Trainer(
        max_epochs=config['training']['max_epochs'],
        callbacks=[checkpoint_callback, lr_monitor],
        logger=logger,
        accelerator=accelerator,
        devices=1,
        log_every_n_steps=1,
        enable_progress_bar=True,
        enable_model_summary=True,
        gradient_clip_val=1.0,
        # No validation if no val samples
        limit_val_batches=0 if n_val == 0 else None,
        check_val_every_n_epoch=1 if n_val > 0 else 999999
    )
    
    # Train
    try:
        trainer.fit(model, datamodule)
        
        print("\n" + "=" * 60)
        print("✓ TRAINING COMPLETED!")
        print("=" * 60)
        
        print(f"\nCheckpoints:")
        print(f"  Best: {checkpoint_callback.best_model_path}")
        print(f"  Last: {checkpoint_callback.last_model_path}")
        
        print(f"\nTo view training logs:")
        print(f"  tensorboard --logdir logs/small_dataset_training")
        
        print(f"\nTo evaluate:")
        print(f"  python src/training/eval.py --checkpoint {checkpoint_callback.last_model_path}")
        
        # List all checkpoints
        import os
        ckpts = sorted([f for f in os.listdir('checkpoints') if f.endswith('.ckpt')])
        if ckpts:
            print(f"\nAll checkpoints ({len(ckpts)}):")
            for ckpt in ckpts:
                size = os.path.getsize(f'checkpoints/{ckpt}') / (1024 * 1024)
                print(f"  - {ckpt} ({size:.1f} MB)")
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("✗ TRAINING FAILED")
        print("=" * 60)
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
