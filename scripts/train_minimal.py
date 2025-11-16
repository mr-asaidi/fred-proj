"""
Simple training script for debugging - trains for just 1 epoch.

Usage:
    python scripts/train_minimal.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from src.data.fred_datamodule import FREDDataModule
from src.training.train_centernet import CenterNetLightningModule


def main():
    """Run minimal training for testing."""
    
    print("=" * 60)
    print("MINIMAL TRAINING TEST")
    print("=" * 60)
    
    # Load config
    with open('configs/train.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"\n✓ Config loaded")
    
    # Override for quick testing
    config['training']['max_epochs'] = 2
    config['data']['batch_size'] = 2
    config['data']['num_workers'] = 0
    
    # Setup data
    print("\nSetting up data...")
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
    
    print(f"✓ Train samples: {len(datamodule.train_dataset)}")
    print(f"✓ Val samples: {len(datamodule.val_dataset)}")
    print(f"✓ Test samples: {len(datamodule.test_dataset)}")
    
    if len(datamodule.train_dataset) == 0:
        print("\n✗ No training samples found!")
        print("  Please add FRED dataset to data/raw/sample_XX/Event/")
        return
    
    # Test one batch
    print("\nTesting data loading...")
    train_loader = datamodule.train_dataloader()
    for batch in train_loader:
        voxels, targets = batch
        print(f"✓ Batch loaded: voxels {voxels.shape}, targets {len(targets)}")
        break
    
    # Create model
    print("\nCreating model...")
    model = CenterNetLightningModule(config)
    print(f"✓ Model created")
    
    # Test forward pass
    print("\nTesting forward pass...")
    model.eval()
    with torch.no_grad():
        outputs = model(voxels)
    print(f"✓ Forward pass OK: heatmap {outputs['heatmap'].shape}")
    
    # Setup checkpoint
    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints',
        filename='test-{epoch:02d}',
        save_last=True,
        save_top_k=1,
        verbose=True
    )
    
    # Determine device
    if torch.cuda.is_available():
        accelerator = 'gpu'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        accelerator = 'mps'
    else:
        accelerator = 'cpu'
    
    print(f"\nUsing device: {accelerator}")
    
    # Create trainer
    print("\nStarting training (2 epochs for testing)...")
    trainer = pl.Trainer(
        max_epochs=2,
        callbacks=[checkpoint_callback],
        accelerator=accelerator,
        devices=1,
        log_every_n_steps=1,
        enable_progress_bar=True,
        enable_model_summary=True,
        limit_train_batches=2,  # Only 2 batches per epoch for quick test
        limit_val_batches=1     # Only 1 validation batch
    )
    
    # Train
    try:
        trainer.fit(model, datamodule)
        
        print("\n" + "=" * 60)
        print("✓ TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"\nCheckpoints saved to: checkpoints/")
        print(f"  - Last: {checkpoint_callback.last_model_path}")
        print(f"  - Best: {checkpoint_callback.best_model_path}")
        
        # List checkpoint files
        import os
        ckpt_files = [f for f in os.listdir('checkpoints') if f.endswith('.ckpt')]
        if ckpt_files:
            print(f"\nCheckpoint files created:")
            for f in ckpt_files:
                print(f"  - {f}")
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("✗ TRAINING FAILED")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        
        print("\n\nDEBUG INFO:")
        print(f"  Device: {accelerator}")
        print(f"  PyTorch version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if hasattr(torch.backends, 'mps'):
            print(f"  MPS available: {torch.backends.mps.is_available()}")


if __name__ == "__main__":
    main()
