"""
Visualization Utilities
Functions for drawing detections and creating visualizations
"""

import cv2
import numpy as np
from typing import List, Tuple
import colorsys

from visionguard.core.detector import DetectionResult


def generate_colors(num_colors: int) -> List[Tuple[int, int, int]]:
    """Generate distinct colors for classes"""
    colors = []
    for i in range(num_colors):
        hue = i / num_colors
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.95)
        bgr = tuple(int(x * 255) for x in reversed(rgb))
        colors.append(bgr)
    return colors


# Pre-generate colors for common number of classes
CLASS_COLORS = generate_colors(20)


def draw_detections(
    image: np.ndarray,
    detections: List[DetectionResult],
    show_confidence: bool = True,
    show_labels: bool = True,
    thickness: int = 2,
    font_scale: float = 0.6
) -> np.ndarray:
    """
    Draw detection boxes and labels on image
    
    Args:
        image: Input image
        detections: List of detections
        show_confidence: Show confidence scores
        show_labels: Show class labels
        thickness: Box line thickness
        font_scale: Font scale for labels
        
    Returns:
        Annotated image
    """
    annotated = image.copy()
    
    for detection in detections:
        # Get color for this class
        color = CLASS_COLORS[detection.class_id % len(CLASS_COLORS)]
        
        # Draw bounding box
        x1, y1, x2, y2 = detection.bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        
        # Prepare label
        if show_labels or show_confidence:
            label_parts = []
            if show_labels:
                label_parts.append(detection.class_name)
            if show_confidence:
                label_parts.append(f"{detection.confidence:.2f}")
            
            label = " ".join(label_parts)
            
            # Calculate label size
            (label_w, label_h), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness
            )
            
            # Draw label background
            cv2.rectangle(
                annotated,
                (x1, y1 - label_h - baseline - 5),
                (x1 + label_w + 5, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated,
                label,
                (x1 + 2, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness - 1
            )
        
        # Draw center point
        cv2.circle(annotated, detection.center, 4, color, -1)
    
    # Draw detection count
    count_text = f"Detections: {len(detections)}"
    cv2.putText(
        annotated,
        count_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )
    
    return annotated


def create_comparison_view(
    original: np.ndarray,
    annotated: np.ndarray,
    title: str = "Detection Results"
) -> np.ndarray:
    """Create side-by-side comparison of original and annotated images"""
    # Ensure same size
    if original.shape != annotated.shape:
        annotated = cv2.resize(annotated, (original.shape[1], original.shape[0]))
    
    # Create side-by-side view
    comparison = np.hstack([original, annotated])
    
    # Add title
    cv2.putText(
        comparison,
        title,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2
    )
    
    return comparison


def draw_heatmap(
    image: np.ndarray,
    detections: List[DetectionResult],
    radius: int = 50,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Create heatmap overlay from detections
    
    Args:
        image: Input image
        detections: List of detections
        radius: Heatmap point radius
        alpha: Overlay transparency
        
    Returns:
        Image with heatmap overlay
    """
    # Create heatmap
    heatmap = np.zeros(image.shape[:2], dtype=np.float32)
    
    for detection in detections:
        cx, cy = detection.center
        cv2.circle(heatmap, (cx, cy), radius, 1.0, -1)
    
    # Normalize and apply colormap
    heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = heatmap.astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Blend with original image
    result = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
    
    return result
