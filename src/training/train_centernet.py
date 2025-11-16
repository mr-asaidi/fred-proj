"""
Training script for CenterNet on FRED dataset.

Usage:
    python src/training/train_centernet.py --config configs/train.yaml
"""

import argparse
import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data.fred_datamodule import FREDDataModule
from src.models.centernet.centernet_small import CenterNetSmall
from src.models.centernet.loss import CenterNetLoss, create_targets
from src.models.centernet.decoder import CenterNetDecoder
from src.utils.box_utils import bbox_iou
import numpy as np


class CenterNetLightningModule(pl.LightningModule):
    """PyTorch Lightning module for CenterNet training."""
    
    def __init__(self, config):
        super().__init__()
        # Store config directly, not through save_hyperparameters
        self.config = config
        # Save hyperparameters for logging
        self.save_hyperparameters(ignore=['config'])
        
        model_config = config['model']
        self.model = CenterNetSmall(
            input_channels=model_config['input_channels'],
            num_classes=model_config['num_classes'],
            backbone_type=model_config['backbone'],
            output_stride=model_config['output_stride']
        )
        
        loss_weights = config['training']['loss_weights']
        self.criterion = CenterNetLoss(
            heatmap_weight=loss_weights['heatmap'],
            wh_weight=loss_weights['wh'],
            offset_weight=loss_weights['offset']
        )
        
        decoder_config = config.get('decoder', {})
        self.decoder = CenterNetDecoder(
            max_objects=decoder_config.get('max_objects', 10),
            score_threshold=decoder_config.get('score_threshold', 0.3),
            nms_kernel=decoder_config.get('nms_kernel', 3)
        )
        
        self.output_stride = model_config['output_stride']
    
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        voxels, targets = batch
        
        outputs = self(voxels)
        
        # Convert bboxes to tensor if needed
        bboxes = []
        for t in targets:
            bbox = t['bbox']
            if isinstance(bbox, np.ndarray):
                bbox = torch.from_numpy(bbox).float()
            elif not isinstance(bbox, torch.Tensor):
                bbox = torch.tensor(bbox, dtype=torch.float32)
            bboxes.append(bbox)
        
        bboxes = torch.stack(bboxes)
        h, w = voxels.shape[2] // self.output_stride, voxels.shape[3] // self.output_stride
        
        target_dict = create_targets(bboxes, (h, w), self.output_stride)
        target_dict = {k: v.to(self.device) for k, v in target_dict.items()}
        
        losses = self.criterion(outputs, target_dict)
        
        self.log('train_loss', losses['total_loss'], prog_bar=True)
        self.log('train_heatmap_loss', losses['heatmap_loss'])
        self.log('train_wh_loss', losses['wh_loss'])
        self.log('train_offset_loss', losses['offset_loss'])
        
        return losses['total_loss']
    
    def validation_step(self, batch, batch_idx):
        voxels, targets = batch
        
        outputs = self(voxels)
        
        # Convert bboxes to tensor if needed
        bboxes = []
        for t in targets:
            bbox = t['bbox']
            if isinstance(bbox, np.ndarray):
                bbox = torch.from_numpy(bbox).float()
            elif not isinstance(bbox, torch.Tensor):
                bbox = torch.tensor(bbox, dtype=torch.float32)
            bboxes.append(bbox)
        
        bboxes = torch.stack(bboxes)
        h, w = voxels.shape[2] // self.output_stride, voxels.shape[3] // self.output_stride
        
        target_dict = create_targets(bboxes, (h, w), self.output_stride)
        target_dict = {k: v.to(self.device) for k, v in target_dict.items()}
        
        losses = self.criterion(outputs, target_dict)
        
        self.log('val_loss', losses['total_loss'], prog_bar=True)
        self.log('val_heatmap_loss', losses['heatmap_loss'])
        self.log('val_wh_loss', losses['wh_loss'])
        self.log('val_offset_loss', losses['offset_loss'])
        
        return losses['total_loss']
    
    def configure_optimizers(self):
        optimizer_config = self.config['optimizer']
        
        if optimizer_config['type'] == 'adam':
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=self.config['training']['learning_rate'],
                weight_decay=self.config['training']['weight_decay'],
                betas=optimizer_config['betas']
            )
        else:
            optimizer = torch.optim.SGD(
                self.parameters(),
                lr=self.config['training']['learning_rate'],
                weight_decay=self.config['training']['weight_decay'],
                momentum=0.9
            )
        
        scheduler_config = self.config['training']['scheduler']
        
        if scheduler_config['type'] == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.config['training']['max_epochs'],
                eta_min=1e-6
            )
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=30,
                gamma=0.1
            )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch'
            }
        }


def train(config_path: str):
    """Train CenterNet model."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Validate config
    assert isinstance(config, dict), f"Config should be a dict, got {type(config)}"
    assert 'model' in config, "Config missing 'model' section"
    assert 'training' in config, "Config missing 'training' section"
    assert 'data' in config, "Config missing 'data' section"
    
    print(f"Loaded config from {config_path}")
    print(f"Config keys: {config.keys()}")
    
    pl.seed_everything(config['seed'])
    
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
    
    # Setup to check dataset
    datamodule.setup()
    
    if len(datamodule.train_dataset) == 0:
        raise ValueError(f"No training samples found in {config['paths']['data_root']}. "
                        f"Please check the data structure: data/raw/sample_XX/Event/events.dat")
    
    print(f"Train samples: {len(datamodule.train_dataset)}")
    print(f"Val samples: {len(datamodule.val_dataset)}")
    print(f"Test samples: {len(datamodule.test_dataset)}")
    
    model = CenterNetLightningModule(config)
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=config['paths']['checkpoint_dir'],
        filename='centernet-{epoch:02d}-{val_loss:.4f}',
        monitor='val_loss',
        mode='min',
        save_top_k=3,
        save_last=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=20,
        mode='min'
    )
    
    logger = TensorBoardLogger(
        config['paths']['log_dir'],
        name=config['experiment_name']
    )
    
    # Determine accelerator - better support for Apple Silicon
    if torch.cuda.is_available():
        accelerator = 'gpu'
        devices = 1
    elif torch.backends.mps.is_available():
        # Apple Silicon MPS support
        accelerator = 'mps'
        devices = 1
    else:
        accelerator = 'cpu'
        devices = 1
    
    print(f"\nUsing accelerator: {accelerator}")
    
    trainer = pl.Trainer(
        max_epochs=config['training']['max_epochs'],
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        gradient_clip_val=config['training']['gradient_clip'],
        accelerator=accelerator,
        devices=devices,
        log_every_n_steps=10,
        enable_progress_bar=True,
        enable_model_summary=True
    )
    
    print("\nStarting training...")
    print(f"Checkpoints will be saved to: {config['paths']['checkpoint_dir']}")
    
    try:
        trainer.fit(model, datamodule)
        
        print("\n" + "=" * 60)
        print("Training completed!")
        print(f"Best model: {checkpoint_callback.best_model_path}")
        print(f"Last checkpoint: {checkpoint_callback.last_model_path}")
        print(f"All checkpoints saved to: {config['paths']['checkpoint_dir']}")
        print("=" * 60)
        
    except Exception as e:
        print("\n" + "=" * 60)
        print(f"Training failed with error: {e}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        
        # Still show checkpoint path if any were saved
        if checkpoint_callback.best_model_path:
            print(f"\nPartial checkpoints may be in: {config['paths']['checkpoint_dir']}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CenterNet on FRED dataset")
    parser.add_argument("--config", type=str, default="configs/train.yaml",
                       help="Path to config file")
    
    args = parser.parse_args()
    
    train(args.config)
