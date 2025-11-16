"""PyTorch Lightning callbacks for CenterNet training."""

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
import matplotlib.pyplot as plt
import torch
from pathlib import Path


class VisualizationCallback(Callback):
    """Callback to visualize predictions during training."""
    
    def __init__(self, log_dir: str, num_samples: int = 4):
        super().__init__()
        self.log_dir = Path(log_dir)
        self.num_samples = num_samples
        self.log_dir.mkdir(parents=True, exist_ok=True)
    
    def on_validation_epoch_end(self, trainer, pl_module):
        """Visualize predictions at end of validation epoch."""
        if trainer.current_epoch % 5 != 0:
            return
        
        val_dataloader = trainer.datamodule.val_dataloader()
        batch = next(iter(val_dataloader))
        
        voxels, targets = batch
        voxels = voxels[:self.num_samples].to(pl_module.device)
        
        with torch.no_grad():
            outputs = pl_module(voxels)
        
        fig, axes = plt.subplots(2, self.num_samples, figsize=(self.num_samples * 4, 8))
        
        for i in range(self.num_samples):
            voxel_sum = voxels[i].cpu().numpy().sum(axis=0)
            
            axes[0, i].imshow(voxel_sum, cmap='gray')
            axes[0, i].set_title(f'Sample {i}')
            axes[0, i].axis('off')
            
            heatmap = outputs['heatmap'][i, 0].cpu().numpy()
            axes[1, i].imshow(heatmap, cmap='hot')
            axes[1, i].set_title(f'Heatmap {i}')
            axes[1, i].axis('off')
        
        plt.tight_layout()
        save_path = self.log_dir / f'predictions_epoch_{trainer.current_epoch}.png'
        plt.savefig(save_path)
        plt.close()


class LearningRateMonitor(Callback):
    """Monitor learning rate during training."""
    
    def on_train_epoch_start(self, trainer, pl_module):
        """Log learning rate at start of each epoch."""
        for i, optimizer in enumerate(trainer.optimizers):
            for j, param_group in enumerate(optimizer.param_groups):
                lr = param_group['lr']
                pl_module.log(f'lr_group_{i}_{j}', lr)
