import numpy as np
from typing import Dict, Tuple, Optional


def events_to_voxel_grid(events: Dict[str, np.ndarray], 
                         num_bins: int,
                         width: int, 
                         height: int,
                         t_start: Optional[int] = None,
                         t_end: Optional[int] = None) -> np.ndarray:
    """
    Convert events to voxel grid representation.
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        num_bins: Number of temporal bins
        width: Sensor width
        height: Sensor height
        t_start: Start timestamp (uses min if None)
        t_end: End timestamp (uses max if None)
        
    Returns:
        Voxel grid of shape (num_bins, height, width)
    """
    if len(events['t']) == 0:
        return np.zeros((num_bins, height, width), dtype=np.float32)
    
    voxel = np.zeros((num_bins, height, width), dtype=np.float32)
    
    t = events['t'].astype(np.float64)
    x = events['x'].astype(np.int32)
    y = events['y'].astype(np.int32)
    p = events['p'].astype(np.float32)
    
    if t_start is None:
        t_start = t.min()
    if t_end is None:
        t_end = t.max()
    
    if t_end <= t_start:
        t_end = t_start + 1
    
    t_norm = (t - t_start) / (t_end - t_start)
    t_norm = np.clip(t_norm, 0, 1 - 1e-6)
    
    bin_idx = (t_norm * num_bins).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, num_bins - 1)
    
    valid_mask = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    
    for i in range(len(events['t'])):
        if valid_mask[i]:
            voxel[bin_idx[i], y[i], x[i]] += p[i]
    
    return voxel


def events_to_image(events: Dict[str, np.ndarray], 
                    width: int, 
                    height: int,
                    accumulate: bool = True) -> np.ndarray:
    """
    Convert events to 2D image.
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        width: Sensor width
        height: Sensor height
        accumulate: If True, accumulate polarities; if False, last polarity wins
        
    Returns:
        Image of shape (height, width)
    """
    image = np.zeros((height, width), dtype=np.float32)
    
    if len(events['t']) == 0:
        return image
    
    x = events['x']
    y = events['y']
    p = events['p']
    
    valid_mask = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    
    if accumulate:
        for i in range(len(events['t'])):
            if valid_mask[i]:
                image[y[i], x[i]] += p[i]
    else:
        for i in range(len(events['t'])):
            if valid_mask[i]:
                image[y[i], x[i]] = p[i]
    
    return image


def normalize_voxel_grid(voxel: np.ndarray, method: str = 'zscore') -> np.ndarray:
    """
    Normalize voxel grid.
    
    Args:
        voxel: Voxel grid of shape (C, H, W)
        method: Normalization method ('zscore', 'minmax', 'none')
        
    Returns:
        Normalized voxel grid
    """
    if method == 'zscore':
        mean = voxel.mean()
        std = voxel.std()
        if std > 0:
            voxel = (voxel - mean) / std
    elif method == 'minmax':
        vmin = voxel.min()
        vmax = voxel.max()
        if vmax > vmin:
            voxel = (voxel - vmin) / (vmax - vmin)
    elif method == 'none':
        pass
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return voxel


def create_time_windows(events: Dict[str, np.ndarray], 
                       window_duration_us: int,
                       stride_us: Optional[int] = None) -> list:
    """
    Create sliding time windows from events.
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        window_duration_us: Window duration in microseconds
        stride_us: Stride in microseconds (defaults to window_duration_us)
        
    Returns:
        List of (t_start, t_end) tuples
    """
    if len(events['t']) == 0:
        return []
    
    if stride_us is None:
        stride_us = window_duration_us
    
    t_min = events['t'].min()
    t_max = events['t'].max()
    
    windows = []
    t_start = t_min
    
    while t_start + window_duration_us <= t_max:
        t_end = t_start + window_duration_us
        windows.append((t_start, t_end))
        t_start += stride_us
    
    if len(windows) == 0:
        windows.append((t_min, t_max))
    
    return windows


def events_to_channels(events: Dict[str, np.ndarray],
                       width: int,
                       height: int) -> np.ndarray:
    """
    Convert events to 2-channel representation (ON/OFF).
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        width: Sensor width
        height: Sensor height
        
    Returns:
        Array of shape (2, height, width) where channel 0 is ON events, channel 1 is OFF events
    """
    channels = np.zeros((2, height, width), dtype=np.float32)
    
    if len(events['t']) == 0:
        return channels
    
    x = events['x']
    y = events['y']
    p = events['p']
    
    valid_mask = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    
    for i in range(len(events['t'])):
        if valid_mask[i]:
            if p[i] > 0:
                channels[0, y[i], x[i]] += 1
            else:
                channels[1, y[i], x[i]] += 1
    
    return channels
