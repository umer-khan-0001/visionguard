"""
Data Augmentation Module
Advanced augmentation strategies for industrial datasets
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from typing import Dict, Optional
from loguru import logger


class AugmentationPipeline:
    """
    Configurable augmentation pipeline for industrial detection
    
    Strategies:
    - Geometric transforms
    - Color/brightness adjustments
    - Noise injection
    - Weather simulation
    - Industrial-specific augmentations
    """
    
    PRESET_CONFIGS = {
        "light": {
            "horizontal_flip": 0.5,
            "rotate_limit": 5,
            "brightness_limit": 0.1,
            "blur_limit": 3
        },
        "medium": {
            "horizontal_flip": 0.5,
            "rotate_limit": 15,
            "brightness_limit": 0.2,
            "blur_limit": 5,
            "noise_prob": 0.3
        },
        "heavy": {
            "horizontal_flip": 0.5,
            "vertical_flip": 0.2,
            "rotate_limit": 25,
            "brightness_limit": 0.3,
            "contrast_limit": 0.2,
            "blur_limit": 7,
            "noise_prob": 0.5,
            "weather_prob": 0.3
        }
    }
    
    def __init__(self, preset: str = "medium", custom_config: Optional[Dict] = None):
        """
        Initialize augmentation pipeline
        
        Args:
            preset: Preset configuration (light, medium, heavy)
            custom_config: Custom augmentation parameters
        """
        self.preset = preset
        self.config = custom_config or self.PRESET_CONFIGS.get(preset, self.PRESET_CONFIGS["medium"])
        self.transform = self._build_pipeline()
        
        logger.info(f"Augmentation pipeline created: {preset}")
    
    def _build_pipeline(self) -> A.Compose:
        """Build albumentations pipeline"""
        transforms = []
        
        # Geometric transforms
        if "horizontal_flip" in self.config:
            transforms.append(
                A.HorizontalFlip(p=self.config["horizontal_flip"])
            )
        
        if "vertical_flip" in self.config:
            transforms.append(
                A.VerticalFlip(p=self.config["vertical_flip"])
            )
        
        if "rotate_limit" in self.config:
            transforms.append(
                A.Rotate(
                    limit=self.config["rotate_limit"],
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5
                )
            )
        
        # Color transforms
        color_transforms = []
        
        if "brightness_limit" in self.config:
            color_transforms.append(
                A.RandomBrightnessContrast(
                    brightness_limit=self.config["brightness_limit"],
                    contrast_limit=self.config.get("contrast_limit", 0.1),
                    p=0.6
                )
            )
        
        if color_transforms:
            transforms.extend(color_transforms)
        
        # Blur and noise
        if "blur_limit" in self.config:
            transforms.append(
                A.OneOf([
                    A.MotionBlur(blur_limit=self.config["blur_limit"]),
                    A.GaussianBlur(blur_limit=self.config["blur_limit"]),
                    A.MedianBlur(blur_limit=self.config["blur_limit"])
                ], p=0.3)
            )
        
        if self.config.get("noise_prob", 0) > 0:
            transforms.append(
                A.GaussNoise(var_limit=(10, 50), p=self.config["noise_prob"])
            )
        
        # Weather simulation
        if self.config.get("weather_prob", 0) > 0:
            transforms.append(
                A.OneOf([
                    A.RandomRain(brightness_coefficient=0.9, p=0.3),
                    A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.3),
                    A.RandomSunFlare(p=0.2)
                ], p=self.config["weather_prob"])
            )
        
        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels'],
                min_visibility=0.3
            )
        )
    
    def augment(self, image: np.ndarray, bboxes: np.ndarray, labels: np.ndarray) -> Dict:
        """
        Apply augmentation to image and annotations
        
        Args:
            image: Input image
            bboxes: Bounding boxes in YOLO format
            labels: Class labels
            
        Returns:
            Augmented image and annotations
        """
        augmented = self.transform(
            image=image,
            bboxes=bboxes,
            class_labels=labels
        )
        
        return augmented
