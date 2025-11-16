import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss for heatmap prediction."""
    
    def __init__(self, alpha: float = 2.0, beta: float = 4.0):
        """
        Initialize focal loss.
        
        Args:
            alpha: Scaling factor for positive examples
            beta: Scaling factor for negative examples
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
    
    def forward(self, pred, target):
        """
        Compute focal loss.
        
        Args:
            pred: Predicted heatmap (B, C, H, W)
            target: Target heatmap (B, C, H, W)
            
        Returns:
            Focal loss value
        """
        pos_mask = target.eq(1).float()
        neg_mask = target.lt(1).float()
        
        neg_weights = torch.pow(1 - target, self.beta)
        
        pos_loss = -torch.log(pred + 1e-12) * torch.pow(1 - pred, self.alpha) * pos_mask
        neg_loss = -torch.log(1 - pred + 1e-12) * torch.pow(pred, self.alpha) * neg_weights * neg_mask
        
        num_pos = pos_mask.sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum()
        
        if num_pos == 0:
            loss = neg_loss
        else:
            loss = (pos_loss + neg_loss) / num_pos
        
        return loss


class RegL1Loss(nn.Module):
    """L1 regression loss."""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target, mask):
        """
        Compute L1 regression loss.
        
        Args:
            pred: Predicted values (B, C, H, W)
            target: Target values (B, C, H, W)
            mask: Binary mask indicating valid positions (B, 1, H, W)
            
        Returns:
            L1 loss value
        """
        mask = mask.unsqueeze(1).expand_as(pred).float()
        
        loss = F.l1_loss(pred * mask, target * mask, reduction='sum')
        num_pos = mask.sum()
        
        if num_pos > 0:
            loss = loss / num_pos
        
        return loss


class CenterNetLoss(nn.Module):
    """Combined loss for CenterNet."""
    
    def __init__(self, 
                 heatmap_weight: float = 1.0,
                 wh_weight: float = 0.1,
                 offset_weight: float = 1.0):
        """
        Initialize CenterNet loss.
        
        Args:
            heatmap_weight: Weight for heatmap loss
            wh_weight: Weight for width/height loss
            offset_weight: Weight for offset loss
        """
        super().__init__()
        
        self.heatmap_weight = heatmap_weight
        self.wh_weight = wh_weight
        self.offset_weight = offset_weight
        
        self.focal_loss = FocalLoss()
        self.reg_loss = RegL1Loss()
    
    def forward(self, outputs, targets):
        """
        Compute total loss.
        
        Args:
            outputs: Model outputs dictionary with keys 'heatmap', 'wh', 'offset'
            targets: Target dictionary with keys 'heatmap', 'wh', 'offset', 'mask'
            
        Returns:
            Dictionary with total loss and individual loss components
        """
        heatmap_loss = self.focal_loss(outputs['heatmap'], targets['heatmap'])
        
        wh_loss = self.reg_loss(outputs['wh'], targets['wh'], targets['mask'])
        offset_loss = self.reg_loss(outputs['offset'], targets['offset'], targets['mask'])
        
        total_loss = (self.heatmap_weight * heatmap_loss + 
                     self.wh_weight * wh_loss + 
                     self.offset_weight * offset_loss)
        
        return {
            'total_loss': total_loss,
            'heatmap_loss': heatmap_loss,
            'wh_loss': wh_loss,
            'offset_loss': offset_loss
        }


def create_targets(bboxes, heatmap_shape, output_stride=4):
    """
    Create target heatmaps and regression targets from bounding boxes.
    
    Args:
        bboxes: Bounding boxes in format (cx, cy, w, h) normalized [0, 1]
        heatmap_shape: Shape of output heatmap (H, W)
        output_stride: Output stride of the network
        
    Returns:
        Dictionary with target tensors
    """
    batch_size = len(bboxes)
    height, width = heatmap_shape
    
    heatmap = torch.zeros((batch_size, 1, height, width))
    wh = torch.zeros((batch_size, 2, height, width))
    offset = torch.zeros((batch_size, 2, height, width))
    mask = torch.zeros((batch_size, height, width))
    
    for b in range(batch_size):
        bbox = bboxes[b]
        
        if bbox.sum() == 0:
            continue
        
        cx, cy, w, h = bbox
        
        cx_map = cx * width
        cy_map = cy * height
        w_map = w * width
        h_map = h * height
        
        ct_x = int(cx_map)
        ct_y = int(cy_map)
        
        if ct_x >= 0 and ct_x < width and ct_y >= 0 and ct_y < height:
            heatmap[b, 0, ct_y, ct_x] = 1.0
            
            wh[b, 0, ct_y, ct_x] = w_map
            wh[b, 1, ct_y, ct_x] = h_map
            
            offset[b, 0, ct_y, ct_x] = cx_map - ct_x
            offset[b, 1, ct_y, ct_x] = cy_map - ct_y
            
            mask[b, ct_y, ct_x] = 1
    
    return {
        'heatmap': heatmap,
        'wh': wh,
        'offset': offset,
        'mask': mask
    }
