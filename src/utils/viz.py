import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import Dict, Optional


def visualize_voxel_grid(voxel: np.ndarray, 
                         save_path: Optional[str] = None,
                         title: str = "Voxel Grid"):
    """
    Visualize voxel grid as multiple temporal bins.
    
    Args:
        voxel: Voxel grid of shape (C, H, W)
        save_path: Optional path to save figure
        title: Figure title
    """
    num_bins = voxel.shape[0]
    
    fig, axes = plt.subplots(1, num_bins, figsize=(num_bins * 3, 3))
    
    if num_bins == 1:
        axes = [axes]
    
    for i in range(num_bins):
        ax = axes[i]
        im = ax.imshow(voxel[i], cmap='RdBu', vmin=-3, vmax=3)
        ax.set_title(f'Bin {i}')
        ax.axis('off')
        plt.colorbar(im, ax=ax)
    
    fig.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def visualize_events(events: Dict[str, np.ndarray],
                     width: int,
                     height: int,
                     save_path: Optional[str] = None):
    """
    Visualize events as image.
    
    Args:
        events: Dictionary with keys 't', 'x', 'y', 'p'
        width: Image width
        height: Image height
        save_path: Optional path to save image
    """
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    x = events['x']
    y = events['y']
    p = events['p']
    
    valid_mask = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    
    for i in range(len(x)):
        if valid_mask[i]:
            if p[i] > 0:
                image[y[i], x[i]] = [255, 0, 0]
            else:
                image[y[i], x[i]] = [0, 0, 255]
    
    if save_path:
        cv2.imwrite(save_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    else:
        plt.figure(figsize=(10, 8))
        plt.imshow(image)
        plt.title('Event Visualization (Red=ON, Blue=OFF)')
        plt.axis('off')
        plt.show()


def draw_bbox_on_image(image: np.ndarray,
                       bbox: np.ndarray,
                       color: tuple = (0, 255, 0),
                       thickness: int = 2,
                       format: str = 'cxcywh') -> np.ndarray:
    """
    Draw bounding box on image.
    
    Args:
        image: Image array
        bbox: Bounding box (cx, cy, w, h) or (x1, y1, x2, y2)
        color: Box color in BGR
        thickness: Line thickness
        format: Box format ('cxcywh' or 'xyxy')
        
    Returns:
        Image with bounding box drawn
    """
    image = image.copy()
    
    if format == 'cxcywh':
        cx, cy, w, h = bbox
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)
    else:
        x1, y1, x2, y2 = map(int, bbox)
    
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    
    return image


def visualize_detection(voxel: np.ndarray,
                        pred_bbox: Optional[np.ndarray] = None,
                        gt_bbox: Optional[np.ndarray] = None,
                        save_path: Optional[str] = None):
    """
    Visualize detection result.
    
    Args:
        voxel: Voxel grid (C, H, W)
        pred_bbox: Predicted bbox (cx, cy, w, h) normalized
        gt_bbox: Ground truth bbox (cx, cy, w, h) normalized
        save_path: Optional path to save figure
    """
    accumulated = voxel.sum(axis=0)
    
    normalized = (accumulated - accumulated.min()) / (accumulated.max() - accumulated.min() + 1e-8)
    image = (normalized * 255).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    height, width = image.shape[:2]
    
    if gt_bbox is not None:
        gt_pixel = gt_bbox.copy()
        gt_pixel[0] *= width
        gt_pixel[1] *= height
        gt_pixel[2] *= width
        gt_pixel[3] *= height
        image = draw_bbox_on_image(image, gt_pixel, color=(0, 255, 0), format='cxcywh')
    
    if pred_bbox is not None:
        pred_pixel = pred_bbox.copy()
        pred_pixel[0] *= width
        pred_pixel[1] *= height
        pred_pixel[2] *= width
        pred_pixel[3] *= height
        image = draw_bbox_on_image(image, pred_pixel, color=(255, 0, 0), format='cxcywh')
    
    if save_path:
        cv2.imwrite(save_path, image)
    else:
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title('Detection (Green=GT, Red=Pred)')
        plt.axis('off')
        plt.show()


def plot_training_curves(train_losses: list, 
                         val_losses: list,
                         save_path: Optional[str] = None):
    """
    Plot training and validation loss curves.
    
    Args:
        train_losses: List of training losses
        val_losses: List of validation losses
        save_path: Optional path to save figure
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Curves')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()
