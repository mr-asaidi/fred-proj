import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from typing import Optional

from .fred_dataset import FREDDataset


def collate_fn(batch):
    """Custom collate function to handle dict targets."""
    voxels = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return voxels, targets


class FREDDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for FRED dataset."""
    
    def __init__(self,
                 data_root: str,
                 batch_size: int = 8,
                 num_workers: int = 4,
                 num_bins: int = 5,
                 window_duration_ms: float = 10.0,
                 normalization: str = 'zscore',
                 train_split: float = 0.8,
                 val_split: float = 0.1,
                 test_split: float = 0.1,
                 use_cache: bool = False):
        """
        Initialize FRED DataModule.
        
        Args:
            data_root: Root directory of dataset
            batch_size: Batch size for training
            num_workers: Number of data loading workers
            num_bins: Number of temporal bins for voxel grid
            window_duration_ms: Time window duration in milliseconds
            normalization: Normalization method
            train_split: Proportion of data for training
            val_split: Proportion of data for validation
            test_split: Proportion of data for testing
            use_cache: Whether to cache preprocessed voxels
        """
        super().__init__()
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.num_bins = num_bins
        self.window_duration_ms = window_duration_ms
        self.normalization = normalization
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.use_cache = use_cache
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    def setup(self, stage: Optional[str] = None):
        """Setup datasets for each stage."""
        full_dataset = FREDDataset(
            data_root=self.data_root,
            num_bins=self.num_bins,
            window_duration_ms=self.window_duration_ms,
            normalization=self.normalization,
            use_cache=self.use_cache
        )
        
        total_size = len(full_dataset)
        train_size = int(self.train_split * total_size)
        val_size = int(self.val_split * total_size)
        test_size = total_size - train_size - val_size
        
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            full_dataset,
            [train_size, val_size, test_size]
        )
    
    def train_dataloader(self):
        """Get training dataloader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=collate_fn
        )
    
    def val_dataloader(self):
        """Get validation dataloader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=collate_fn
        )
    
    def test_dataloader(self):
        """Get test dataloader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=collate_fn
        )
