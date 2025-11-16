import numpy as np
import torch
from typing import Tuple


def bbox_iou(box1: np.ndarray, box2: np.ndarray, format: str = 'cxcywh') -> float:
    """
    Calculate IoU between two bounding boxes.
    
    Args:
        box1: First box (cx, cy, w, h) or (x1, y1, x2, y2)
        box2: Second box (cx, cy, w, h) or (x1, y1, x2, y2)
        format: Box format ('cxcywh' or 'xyxy')
        
    Returns:
        IoU value
    """
    if format == 'cxcywh':
        box1_xyxy = cxcywh_to_xyxy(box1)
        box2_xyxy = cxcywh_to_xyxy(box2)
    else:
        box1_xyxy = box1
        box2_xyxy = box2
    
    x1_inter = max(box1_xyxy[0], box2_xyxy[0])
    y1_inter = max(box1_xyxy[1], box2_xyxy[1])
    x2_inter = min(box1_xyxy[2], box2_xyxy[2])
    y2_inter = min(box1_xyxy[3], box2_xyxy[3])
    
    inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
    
    box1_area = (box1_xyxy[2] - box1_xyxy[0]) * (box1_xyxy[3] - box1_xyxy[1])
    box2_area = (box2_xyxy[2] - box2_xyxy[0]) * (box2_xyxy[3] - box2_xyxy[1])
    
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    iou = inter_area / union_area
    return iou


def cxcywh_to_xyxy(box: np.ndarray) -> np.ndarray:
    """
    Convert box from (cx, cy, w, h) to (x1, y1, x2, y2).
    
    Args:
        box: Box in (cx, cy, w, h) format
        
    Returns:
        Box in (x1, y1, x2, y2) format
    """
    cx, cy, w, h = box
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return np.array([x1, y1, x2, y2])


def xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    """
    Convert box from (x1, y1, x2, y2) to (cx, cy, w, h).
    
    Args:
        box: Box in (x1, y1, x2, y2) format
        
    Returns:
        Box in (cx, cy, w, h) format
    """
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    return np.array([cx, cy, w, h])


def denormalize_bbox(bbox: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Denormalize bounding box from [0, 1] to pixel coordinates.
    
    Args:
        bbox: Normalized bbox (cx, cy, w, h) in [0, 1]
        width: Image width
        height: Image height
        
    Returns:
        Denormalized bbox in pixels
    """
    bbox = bbox.copy()
    bbox[0] *= width
    bbox[1] *= height
    bbox[2] *= width
    bbox[3] *= height
    return bbox


def normalize_bbox(bbox: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Normalize bounding box from pixels to [0, 1].
    
    Args:
        bbox: Bbox (cx, cy, w, h) in pixels
        width: Image width
        height: Image height
        
    Returns:
        Normalized bbox in [0, 1]
    """
    bbox = bbox.copy()
    bbox[0] /= width
    bbox[1] /= height
    bbox[2] /= width
    bbox[3] /= height
    return bbox


def clip_bbox(bbox: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Clip bounding box to image boundaries.
    
    Args:
        bbox: Bbox in (x1, y1, x2, y2) format
        width: Image width
        height: Image height
        
    Returns:
        Clipped bbox
    """
    bbox = bbox.copy()
    bbox[0] = max(0, min(bbox[0], width))
    bbox[1] = max(0, min(bbox[1], height))
    bbox[2] = max(0, min(bbox[2], width))
    bbox[3] = max(0, min(bbox[3], height))
    return bbox
