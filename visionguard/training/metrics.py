"""
Metrics Calculation Module
Custom metrics for industrial object detection
"""

import numpy as np
from typing import List, Dict
from sklearn.metrics import confusion_matrix, classification_report
from loguru import logger


class MetricsCalculator:
    """
    Calculate detection and classification metrics
    
    Metrics:
    - mAP (mean Average Precision)
    - Precision, Recall, F1
    - Confusion Matrix
    - Class-wise performance
    - Safety-critical metrics
    """
    
    def __init__(self, class_names: List[str], iou_threshold: float = 0.5):
        """
        Initialize metrics calculator
        
        Args:
            class_names: List of class names
            iou_threshold: IOU threshold for TP/FP
        """
        self.class_names = class_names
        self.iou_threshold = iou_threshold
        self.num_classes = len(class_names)
    
    def calculate_iou(
        self,
        box1: np.ndarray,
        box2: np.ndarray
    ) -> float:
        """Calculate Intersection over Union"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def calculate_map(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict],
        iou_thresholds: List[float] = None
    ) -> Dict[str, float]:
        """
        Calculate mAP at different IOU thresholds
        
        Args:
            predictions: List of prediction dictionaries
            ground_truth: List of ground truth dictionaries
            iou_thresholds: IOU thresholds to evaluate
            
        Returns:
            Dictionary with mAP scores
        """
        if iou_thresholds is None:
            iou_thresholds = [0.5, 0.75]
        
        map_scores = {}
        
        for iou_thresh in iou_thresholds:
            ap_per_class = []
            
            for class_id in range(self.num_classes):
                # Filter by class
                class_preds = [p for p in predictions if p['class_id'] == class_id]
                class_gt = [g for g in ground_truth if g['class_id'] == class_id]
                
                if len(class_gt) == 0:
                    continue
                
                # Calculate AP for this class
                ap = self._calculate_ap(class_preds, class_gt, iou_thresh)
                ap_per_class.append(ap)
            
            map_scores[f"mAP@{iou_thresh}"] = np.mean(ap_per_class) if ap_per_class else 0
        
        return map_scores
    
    def _calculate_ap(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict],
        iou_threshold: float
    ) -> float:
        """Calculate Average Precision for a single class"""
        if not predictions or not ground_truth:
            return 0.0
        
        # Sort predictions by confidence
        predictions = sorted(predictions, key=lambda x: x['confidence'], reverse=True)
        
        true_positives = np.zeros(len(predictions))
        false_positives = np.zeros(len(predictions))
        num_gt = len(ground_truth)
        detected = set()
        
        for i, pred in enumerate(predictions):
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(ground_truth):
                if gt_idx in detected:
                    continue
                
                iou = self.calculate_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou >= iou_threshold and best_gt_idx != -1:
                true_positives[i] = 1
                detected.add(best_gt_idx)
            else:
                false_positives[i] = 1
        
        # Calculate precision and recall
        tp_cumsum = np.cumsum(true_positives)
        fp_cumsum = np.cumsum(false_positives)
        
        recalls = tp_cumsum / num_gt
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
        
        # Calculate AP using 11-point interpolation
        ap = 0
        for t in np.linspace(0, 1, 11):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11
        
        return ap
    
    def confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> np.ndarray:
        """Calculate confusion matrix"""
        return confusion_matrix(y_true, y_pred, labels=list(range(self.num_classes)))
    
    def classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> str:
        """Generate classification report"""
        return classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            zero_division=0
        )
