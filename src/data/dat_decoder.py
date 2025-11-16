import struct
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional


class DatDecoder:
    """Decoder for Prophesee Metavision .dat files."""
    
    def __init__(self, dat_path: str):
        """
        Initialize DAT decoder.
        
        Args:
            dat_path: Path to .dat file
        """
        self.dat_path = Path(dat_path)
        self.header = self._parse_header()
        
    def _parse_header(self) -> Dict:
        """Parse the .dat file header."""
        header = {
            'width': 640,
            'height': 480,
            'record_size': 8
        }
        
        if not self.dat_path.exists():
            return header
        
        # Try multiple encodings for .dat file
        encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(self.dat_path, 'r', encoding=encoding, errors='ignore') as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith('%'):
                            if 'Width' in line or 'width' in line:
                                try:
                                    header['width'] = int(line.split(':')[-1].strip())
                                except:
                                    pass
                            elif 'Height' in line or 'height' in line:
                                try:
                                    header['height'] = int(line.split(':')[-1].strip())
                                except:
                                    pass
                            elif 'evt' in line.lower() and 'size' in line.lower():
                                try:
                                    header['record_size'] = int(line.split(':')[-1].strip())
                                except:
                                    pass
                        else:
                            break
                break  # Successfully read the file
            except (UnicodeDecodeError, IOError):
                continue  # Try next encoding
                    
        return header
    
    def get_sensor_resolution(self) -> Tuple[int, int]:
        """Get sensor width and height."""
        return self.header['width'], self.header['height']
    
    def get_record_size(self) -> int:
        """Get event record size in bytes."""
        return self.header['record_size']


class RawEventDecoder:
    """Decoder for .raw binary event files."""
    
    def __init__(self, raw_path: str, width: int = 640, height: int = 480):
        """
        Initialize RAW decoder.
        
        Args:
            raw_path: Path to .raw file
            width: Sensor width
            height: Sensor height
        """
        self.raw_path = Path(raw_path)
        self.width = width
        self.height = height
        
    def decode_events(self, max_events: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Decode raw event data.
        
        Args:
            max_events: Maximum number of events to read (None for all)
            
        Returns:
            Dictionary with keys: 't', 'x', 'y', 'p'
        """
        if not self.raw_path.exists():
            return {
                't': np.array([], dtype=np.int64),
                'x': np.array([], dtype=np.int16),
                'y': np.array([], dtype=np.int16),
                'p': np.array([], dtype=np.int8)
            }
        
        with open(self.raw_path, 'rb') as f:
            data = f.read()
        
        num_events = len(data) // 8
        if max_events is not None:
            num_events = min(num_events, max_events)
        
        events = {
            't': np.zeros(num_events, dtype=np.int64),
            'x': np.zeros(num_events, dtype=np.int16),
            'y': np.zeros(num_events, dtype=np.int16),
            'p': np.zeros(num_events, dtype=np.int8)
        }
        
        for i in range(num_events):
            offset = i * 8
            t32, w32 = struct.unpack('<II', data[offset:offset+8])
            
            x = w32 & 0x3FFF
            y = (w32 >> 14) & 0x3FFF
            pol = (w32 >> 28) & 0xF
            
            events['t'][i] = t32
            events['x'][i] = x
            events['y'][i] = y
            events['p'][i] = 1 if pol > 0 else -1
        
        return events
    
    def decode_time_window(self, t_start_us: int, t_end_us: int) -> Dict[str, np.ndarray]:
        """
        Decode events within a specific time window.
        
        Args:
            t_start_us: Start time in microseconds
            t_end_us: End time in microseconds
            
        Returns:
            Dictionary with keys: 't', 'x', 'y', 'p'
        """
        all_events = self.decode_events()
        
        mask = (all_events['t'] >= t_start_us) & (all_events['t'] < t_end_us)
        
        return {
            't': all_events['t'][mask],
            'x': all_events['x'][mask],
            'y': all_events['y'][mask],
            'p': all_events['p'][mask]
        }


def load_events_from_dat_raw(dat_path: str, raw_path: str, 
                              max_events: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], Dict]:
    """
    Load events from .dat and .raw files.
    
    Args:
        dat_path: Path to .dat file
        raw_path: Path to .raw file
        max_events: Maximum number of events to read
        
    Returns:
        Tuple of (events dict, header dict)
    """
    dat_decoder = DatDecoder(dat_path)
    header = dat_decoder.header
    
    width, height = dat_decoder.get_sensor_resolution()
    raw_decoder = RawEventDecoder(raw_path, width, height)
    
    events = raw_decoder.decode_events(max_events)
    
    return events, header
