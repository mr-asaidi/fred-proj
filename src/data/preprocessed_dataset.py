"""
PyTorch Dataset for loading preprocessed .pkl files.

Usage:
    from src.data.preprocessed_dataset import PreprocessedDataset
"""

import torch
from torch.utils.data import Dataset
import pickle
from pathlib import Path
import numpy as np
import pytorch_lightning as pl


class PreprocessedDataset(Dataset):
    """Dataset for loading preprocessed voxel grids from .pkl files."""
    
    def __init__(self, pkl_dir: str):
        """
        Initialize dataset.
        
        Args:
            pkl_dir: Directory containing .pkl files
        """
        self.pkl_dir = Path(pkl_dir)
        self.samples = sorted(self.pkl_dir.glob("*.pkl"))
        
        if len(self.samples) == 0:
            raise ValueError(f"No .pkl files found in {pkl_dir}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Load a sample.
        
        Returns:
            voxel: Tensor of shape (C, H, W)
            target: Dict with bbox and metadata
        """
        with open(self.samples[idx], 'rb') as f:
            data = pickle.load(f)
        
        # Convert to tensors
        voxel = torch.from_numpy(data['voxel'].astype(np.float32))
        bbox = torch.from_numpy(data['bbox'].astype(np.float32))
        
        width = int(data['width'])
        height = int(data['height'])
        
        # Normalize bbox to [0, 1] for CenterNet
        bbox_norm = bbox.clone()
        bbox_norm[0] /= width   # cx
        bbox_norm[1] /= height  # cy
        bbox_norm[2] /= width   # w
        bbox_norm[3] /= height  # h
        
        target = {
            'bbox': bbox_norm,
            'bbox_pixels': bbox,
            'width': width,
            'height': height,
            'class_id': 0  # Single class (drone)
        }
        
        return voxel, target


class PreprocessedDataModule(pl.LightningDataModule):
    """DataModule for preprocessed dataset."""
    
    def __init__(
        self,
        pkl_dir: str,
        batch_size: int = 8,
        num_workers: int = 4,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1
    ):
        super().__init__()
        self.pkl_dir = pkl_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        
    def setup(self, stage=None):
        """Split dataset into train/val/test."""
        from torch.utils.data import random_split
        
        full_dataset = PreprocessedDataset(self.pkl_dir)
        total = len(full_dataset)
        
        train_size = int(total * self.train_split)
        val_size = int(total * self.val_split)
        test_size = total - train_size - val_size
        
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            full_dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        print(f"Dataset split:")
        print(f"  Train: {len(self.train_dataset)}")
        print(f"  Val:   {len(self.val_dataset)}")
        print(f"  Test:  {len(self.test_dataset)}")
    
    def collate_fn(self, batch):
        """Custom collate function for dict targets."""
        voxels = torch.stack([item[0] for item in batch])
        targets = [item[1] for item in batch]
        return voxels, targets
    
    def train_dataloader(self):
        from torch.utils.data import DataLoader
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,  # MPS doesn't support multiprocessing
            collate_fn=self.collate_fn,
            pin_memory=False
        )
    
    def val_dataloader(self):
        from torch.utils.data import DataLoader
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,  # MPS doesn't support multiprocessing
            collate_fn=self.collate_fn,
            pin_memory=False
        )
    
    def test_dataloader(self):
        from torch.utils.data import DataLoader
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,  # MPS doesn't support multiprocessing
            collate_fn=self.collate_fn,
            pin_memory=False
        )
