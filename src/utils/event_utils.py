import numpy as np
from typing import Dict


def filter_events_by_time(events: Dict[str, np.ndarray],
                         t_start: int,
                         t_end: int) -> Dict[str, np.ndarray]:
    """
    Filter events by time window.
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        t_start: Start timestamp (microseconds)
        t_end: End timestamp (microseconds)
        
    Returns:
        Filtered events dictionary
    """
    mask = (events['t'] >= t_start) & (events['t'] < t_end)
    
    return {
        't': events['t'][mask],
        'x': events['x'][mask],
        'y': events['y'][mask],
        'p': events['p'][mask]
    }


def filter_events_by_bbox(events: Dict[str, np.ndarray],
                         bbox: np.ndarray,
                         width: int,
                         height: int) -> Dict[str, np.ndarray]:
    """
    Filter events within a bounding box.
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        bbox: Bounding box (cx, cy, w, h) normalized [0, 1]
        width: Image width
        height: Image height
        
    Returns:
        Filtered events dictionary
    """
    cx, cy, w, h = bbox
    
    x1 = int((cx - w/2) * width)
    y1 = int((cy - h/2) * height)
    x2 = int((cx + w/2) * width)
    y2 = int((cy + h/2) * height)
    
    x = events['x']
    y = events['y']
    
    mask = (x >= x1) & (x < x2) & (y >= y1) & (y < y2)
    
    return {
        't': events['t'][mask],
        'x': events['x'][mask],
        'y': events['y'][mask],
        'p': events['p'][mask]
    }


def compute_event_rate(events: Dict[str, np.ndarray],
                      window_us: int = 1000) -> float:
    """
    Compute average event rate.
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        window_us: Time window in microseconds
        
    Returns:
        Event rate in events/second
    """
    if len(events['t']) == 0:
        return 0.0
    
    duration_us = events['t'].max() - events['t'].min()
    
    if duration_us == 0:
        return 0.0
    
    rate = len(events['t']) / (duration_us / 1e6)
    
    return rate


def subsample_events(events: Dict[str, np.ndarray],
                    ratio: float = 0.5,
                    seed: int = 42) -> Dict[str, np.ndarray]:
    """
    Randomly subsample events.
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        ratio: Subsampling ratio (0, 1]
        seed: Random seed
        
    Returns:
        Subsampled events dictionary
    """
    np.random.seed(seed)
    
    n_events = len(events['t'])
    n_keep = int(n_events * ratio)
    
    indices = np.random.choice(n_events, n_keep, replace=False)
    indices = np.sort(indices)
    
    return {
        't': events['t'][indices],
        'x': events['x'][indices],
        'y': events['y'][indices],
        'p': events['p'][indices]
    }


def reverse_polarity(events: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Reverse event polarity (data augmentation).
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        
    Returns:
        Events with reversed polarity
    """
    return {
        't': events['t'].copy(),
        'x': events['x'].copy(),
        'y': events['y'].copy(),
        'p': -events['p']
    }


def flip_events_horizontal(events: Dict[str, np.ndarray],
                          width: int) -> Dict[str, np.ndarray]:
    """
    Flip events horizontally (data augmentation).
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        width: Image width
        
    Returns:
        Horizontally flipped events
    """
    return {
        't': events['t'].copy(),
        'x': width - 1 - events['x'],
        'y': events['y'].copy(),
        'p': events['p'].copy()
    }


def flip_events_vertical(events: Dict[str, np.ndarray],
                        height: int) -> Dict[str, np.ndarray]:
    """
    Flip events vertically (data augmentation).
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        height: Image height
        
    Returns:
        Vertically flipped events
    """
    return {
        't': events['t'].copy(),
        'x': events['x'].copy(),
        'y': height - 1 - events['y'],
        'p': events['p'].copy()
    }
