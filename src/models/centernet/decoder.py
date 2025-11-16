import torch
import torch.nn.functional as F
from typing import List, Tuple


class CenterNetDecoder:
    """Decoder for CenterNet predictions."""
    
    def __init__(self, 
                 max_objects: int = 10,
                 score_threshold: float = 0.3,
                 nms_kernel: int = 3):
        """
        Initialize decoder.
        
        Args:
            max_objects: Maximum number of objects to detect
            score_threshold: Minimum score threshold for detection
            nms_kernel: Kernel size for NMS pooling
        """
        self.max_objects = max_objects
        self.score_threshold = score_threshold
        self.nms_kernel = nms_kernel
    
    def _nms(self, heatmap: torch.Tensor) -> torch.Tensor:
        """
        Apply NMS using max pooling.
        
        Args:
            heatmap: Heatmap tensor (B, C, H, W)
            
        Returns:
            NMS heatmap
        """
        pad = (self.nms_kernel - 1) // 2
        
        hmax = F.max_pool2d(
            heatmap, 
            kernel_size=self.nms_kernel, 
            stride=1, 
            padding=pad
        )
        
        keep = (hmax == heatmap).float()
        return heatmap * keep
    
    def _topk(self, heatmap: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get top-k peaks from heatmap.
        
        Args:
            heatmap: Heatmap tensor (B, C, H, W)
            
        Returns:
            Tuple of (scores, indices, classes, ys, xs)
        """
        batch_size, num_classes, height, width = heatmap.shape
        
        topk_scores, topk_inds = torch.topk(heatmap.view(batch_size, num_classes, -1), self.max_objects)
        
        topk_inds = topk_inds % (height * width)
        topk_ys = (topk_inds // width).float()
        topk_xs = (topk_inds % width).float()
        
        topk_score, topk_ind = torch.topk(topk_scores.view(batch_size, -1), self.max_objects)
        topk_clses = (topk_ind // self.max_objects).int()
        topk_inds = topk_inds.view(batch_size, -1).gather(1, topk_ind)
        
        topk_ys = topk_ys.view(batch_size, -1).gather(1, topk_ind)
        topk_xs = topk_xs.view(batch_size, -1).gather(1, topk_ind)
        
        return topk_score, topk_inds, topk_clses, topk_ys, topk_xs
    
    def decode(self, outputs: dict, output_stride: int = 4) -> List[dict]:
        """
        Decode model outputs to bounding boxes.
        
        Args:
            outputs: Model outputs with keys 'heatmap', 'wh', 'offset'
            output_stride: Output stride of the network
            
        Returns:
            List of detection dictionaries for each batch item
        """
        heatmap = outputs['heatmap']
        wh = outputs['wh']
        offset = outputs['offset']
        
        batch_size = heatmap.shape[0]
        height = heatmap.shape[2]
        width = heatmap.shape[3]
        
        heatmap = self._nms(heatmap)
        
        scores, inds, clses, ys, xs = self._topk(heatmap)
        
        offset = offset.view(batch_size, 2, -1).transpose(2, 1)
        offset = offset.gather(1, inds.unsqueeze(2).expand(batch_size, self.max_objects, 2))
        
        wh = wh.view(batch_size, 2, -1).transpose(2, 1)
        wh = wh.gather(1, inds.unsqueeze(2).expand(batch_size, self.max_objects, 2))
        
        xs = xs + offset[..., 0]
        ys = ys + offset[..., 1]
        
        xs = xs * output_stride
        ys = ys * output_stride
        w = wh[..., 0]
        h = wh[..., 1]
        
        detections = []
        for b in range(batch_size):
            valid_mask = scores[b] > self.score_threshold
            
            batch_detections = {
                'scores': scores[b][valid_mask],
                'boxes': torch.stack([
                    xs[b][valid_mask],
                    ys[b][valid_mask],
                    w[b][valid_mask],
                    h[b][valid_mask]
                ], dim=1),
                'classes': clses[b][valid_mask]
            }
            
            detections.append(batch_detections)
        
        return detections
