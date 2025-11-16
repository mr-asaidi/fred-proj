import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from typing import Dict, Tuple, Optional, List

from .dat_decoder import load_events_from_dat_raw, RawEventDecoder
from .event_representation import events_to_voxel_grid, normalize_voxel_grid, create_time_windows


class FREDDataset(Dataset):
    """PyTorch Dataset for FRED event-based drone detection."""
    
    def __init__(self,
                 data_root: str,
                 num_bins: int = 5,
                 window_duration_ms: float = 10.0,
                 normalization: str = 'zscore',
                 split: str = 'train',
                 transform=None,
                 use_cache: bool = False):
        """
        Initialize FRED dataset.
        
        Args:
            data_root: Root directory containing .dat, .raw files
            num_bins: Number of temporal bins for voxel grid
            window_duration_ms: Time window duration in milliseconds
            normalization: Normalization method ('zscore', 'minmax', 'none')
            split: Dataset split ('train', 'val', 'test')
            transform: Optional transforms to apply
            use_cache: Whether to cache preprocessed voxels
        """
        self.data_root = Path(data_root)
        self.num_bins = num_bins
        self.window_duration_us = int(window_duration_ms * 1000)
        self.normalization = normalization
        self.split = split
        self.transform = transform
        self.use_cache = use_cache
        
        self.samples = self._load_samples()
        
        if self.use_cache:
            self.cache = {}
        
    def _load_samples(self) -> List[Dict]:
        """Load list of samples from data directory."""
        samples = []
        
        sample_folders = [d for d in self.data_root.iterdir() if d.is_dir() and d.name.startswith('sample_')]
        
        for sample_folder in sorted(sample_folders):
            event_dir = sample_folder / "Event"
            
            if not event_dir.exists():
                continue
            
            dat_file = event_dir / "events.dat"
            raw_file = event_dir / "events.raw"
            
            if not dat_file.exists() or not raw_file.exists():
                continue
            
            event_yolo_dir = sample_folder / "Event_YOLO"
            yolo_files = []
            if event_yolo_dir.exists():
                yolo_files = list(event_yolo_dir.glob("*.txt"))
            
            sample = {
                'dat_path': str(dat_file),
                'raw_path': str(raw_file),
                'yolo_annotations': [str(f) for f in yolo_files] if yolo_files else [],
                'sample_name': sample_folder.name
            }
            samples.append(sample)
        
        return samples
    
    def _load_yolo_annotation(self, yolo_path: str, width: int, height: int) -> Dict:
        """
        Load YOLO annotation file.
        
        Args:
            yolo_path: Path to YOLO annotation file
            width: Image width
            height: Image height
            
        Returns:
            Dictionary with bbox information
        """
        if not Path(yolo_path).exists():
            return {'bbox': np.array([0, 0, 0, 0], dtype=np.float32), 'class_id': 0}
        
        with open(yolo_path, 'r') as f:
            lines = f.readlines()
        
        if len(lines) == 0:
            return {'bbox': np.array([0, 0, 0, 0], dtype=np.float32), 'class_id': 0}
        
        parts = lines[0].strip().split()
        if len(parts) >= 5:
            class_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            
            bbox = np.array([cx, cy, w, h], dtype=np.float32)
            
            return {'bbox': bbox, 'class_id': class_id}
        
        return {'bbox': np.array([0, 0, 0, 0], dtype=np.float32), 'class_id': 0}
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (voxel_grid, target_dict)
        """
        if self.use_cache and idx in self.cache:
            return self.cache[idx]
        
        sample = self.samples[idx]
        
        events, header = load_events_from_dat_raw(
            sample['dat_path'], 
            sample['raw_path']
        )
        
        width = header['width']
        height = header['height']
        
        voxel = events_to_voxel_grid(
            events,
            num_bins=self.num_bins,
            width=width,
            height=height
        )
        
        voxel = normalize_voxel_grid(voxel, method=self.normalization)
        
        target = {
            'bbox': torch.from_numpy(np.array([0, 0, 0, 0], dtype=np.float32)),
            'class_id': 0,
            'width': width,
            'height': height
        }
        
        if sample['yolo_annotations']:
            annotation = self._load_yolo_annotation(
                sample['yolo_annotations'][0], 
                width, 
                height
            )
            target['bbox'] = torch.from_numpy(annotation['bbox'])
            target['class_id'] = annotation['class_id']
        
        voxel_tensor = torch.from_numpy(voxel).float()
        
        if self.transform:
            voxel_tensor, target = self.transform(voxel_tensor, target)
        
        if self.use_cache:
            self.cache[idx] = (voxel_tensor, target)
        
        return voxel_tensor, target


class FREDWindowDataset(Dataset):
    """FRED dataset with sliding time windows."""
    
    def __init__(self,
                 data_root: str,
                 num_bins: int = 5,
                 window_duration_ms: float = 10.0,
                 stride_ms: Optional[float] = None,
                 normalization: str = 'zscore',
                 transform=None):
        """
        Initialize windowed FRED dataset.
        
        Args:
            data_root: Root directory containing .dat, .raw files
            num_bins: Number of temporal bins for voxel grid
            window_duration_ms: Time window duration in milliseconds
            stride_ms: Stride between windows in milliseconds (defaults to window_duration_ms)
            normalization: Normalization method
            transform: Optional transforms
        """
        self.data_root = Path(data_root)
        self.num_bins = num_bins
        self.window_duration_us = int(window_duration_ms * 1000)
        self.stride_us = int(stride_ms * 1000) if stride_ms else self.window_duration_us
        self.normalization = normalization
        self.transform = transform
        
        self.windows = self._create_windows()
    
    def _create_windows(self) -> List[Dict]:
        """Create list of time windows from all recordings."""
        windows = []
        
        sample_folders = [d for d in self.data_root.iterdir() if d.is_dir() and d.name.startswith('sample_')]
        
        for sample_folder in sorted(sample_folders):
            event_dir = sample_folder / "Event"
            
            if not event_dir.exists():
                continue
            
            dat_file = event_dir / "events.dat"
            raw_file = event_dir / "events.raw"
            
            if not dat_file.exists() or not raw_file.exists():
                continue
            
            events, header = load_events_from_dat_raw(str(dat_file), str(raw_file))
            
            time_windows = create_time_windows(
                events,
                self.window_duration_us,
                self.stride_us
            )
            
            for t_start, t_end in time_windows:
                windows.append({
                    'raw_path': str(raw_file),
                    't_start': t_start,
                    't_end': t_end,
                    'width': header['width'],
                    'height': header['height'],
                    'sample_name': sample_folder.name
                })
        
        return windows
    
    def __len__(self) -> int:
        return len(self.windows)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """Get a time window sample."""
        window = self.windows[idx]
        
        decoder = RawEventDecoder(window['raw_path'], window['width'], window['height'])
        events = decoder.decode_time_window(window['t_start'], window['t_end'])
        
        voxel = events_to_voxel_grid(
            events,
            num_bins=self.num_bins,
            width=window['width'],
            height=window['height'],
            t_start=window['t_start'],
            t_end=window['t_end']
        )
        
        voxel = normalize_voxel_grid(voxel, method=self.normalization)
        voxel_tensor = torch.from_numpy(voxel).float()
        
        target = {
            'bbox': np.array([0, 0, 0, 0], dtype=np.float32),
            'class_id': 0,
            'width': window['width'],
            'height': window['height']
        }
        
        if self.transform:
            voxel_tensor, target = self.transform(voxel_tensor, target)
        
        return voxel_tensor, target
