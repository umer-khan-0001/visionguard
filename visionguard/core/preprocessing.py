"""
Image Preprocessing Module
Handles image preprocessing for optimal detection performance
"""

from typing import Tuple, Optional
import numpy as np
import cv2
from loguru import logger


class ImagePreprocessor:
    """
    Image preprocessing pipeline for YOLO detection
    
    Features:
    - Automatic resizing with aspect ratio preservation
    - Normalization
    - Color space conversion
    - Denoising
    - Contrast enhancement
    """
    
    def __init__(
        self,
        target_size: int = 640,
        maintain_aspect: bool = True,
        normalize: bool = False,
        denoise: bool = False,
        enhance_contrast: bool = False,
        letterbox_color: Tuple[int, int, int] = (114, 114, 114)
    ):
        """
        Initialize preprocessor
        
        Args:
            target_size: Target image size (640 for YOLO default)
            maintain_aspect: Maintain aspect ratio during resize
            normalize: Normalize pixel values to [0, 1]
            denoise: Apply denoising filter
            enhance_contrast: Apply CLAHE for contrast enhancement
            letterbox_color: Color for letterbox padding (BGR)
        """
        self.target_size = target_size
        self.maintain_aspect = maintain_aspect
        self.normalize = normalize
        self.denoise = denoise
        self.enhance_contrast = enhance_contrast
        self.letterbox_color = letterbox_color
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Apply preprocessing pipeline to image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Preprocessed image
        """
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")
        
        # Store original dimensions
        original_shape = image.shape[:2]
        
        # Denoise if requested
        if self.denoise:
            image = self._denoise(image)
        
        # Enhance contrast if requested
        if self.enhance_contrast:
            image = self._enhance_contrast(image)
        
        # Resize with letterbox if maintaining aspect ratio
        if self.maintain_aspect:
            image = self._letterbox_resize(image)
        else:
            image = cv2.resize(image, (self.target_size, self.target_size))
        
        # Normalize if requested
        if self.normalize:
            image = image.astype(np.float32) / 255.0
        
        logger.debug(
            f"Preprocessed: {original_shape} -> {image.shape}, "
            f"dtype: {image.dtype}"
        )
        
        return image
    
    def _letterbox_resize(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image with letterbox to maintain aspect ratio
        
        Args:
            image: Input image
            
        Returns:
            Resized image with letterbox padding
        """
        h, w = image.shape[:2]
        
        # Calculate scaling factor
        scale = min(self.target_size / h, self.target_size / w)
        
        # Calculate new dimensions
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create letterbox canvas
        canvas = np.full(
            (self.target_size, self.target_size, 3),
            self.letterbox_color,
            dtype=image.dtype
        )
        
        # Calculate padding offsets (center the image)
        top = (self.target_size - new_h) // 2
        left = (self.target_size - new_w) // 2
        
        # Place resized image on canvas
        canvas[top:top+new_h, left:left+new_w] = resized
        
        return canvas
    
    def _denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Apply denoising filter
        
        Args:
            image: Input image
            
        Returns:
            Denoised image
        """
        # Use Non-local Means Denoising
        if len(image.shape) == 3:
            denoised = cv2.fastNlMeansDenoisingColored(
                image,
                None,
                h=10,
                hColor=10,
                templateWindowSize=7,
                searchWindowSize=21
            )
        else:
            denoised = cv2.fastNlMeansDenoising(
                image,
                None,
                h=10,
                templateWindowSize=7,
                searchWindowSize=21
            )
        
        logger.debug("Applied denoising filter")
        return denoised
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance image contrast using CLAHE
        
        Args:
            image: Input image
            
        Returns:
            Contrast-enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # Split channels
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        # Merge channels
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        
        # Convert back to BGR
        enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        logger.debug("Applied contrast enhancement")
        return enhanced
    
    def batch_preprocess(
        self,
        images: list[np.ndarray]
    ) -> list[np.ndarray]:
        """
        Preprocess multiple images
        
        Args:
            images: List of input images
            
        Returns:
            List of preprocessed images
        """
        return [self.preprocess(img) for img in images]
    
    def reverse_letterbox(
        self,
        coords: Tuple[int, int, int, int],
        original_size: Tuple[int, int]
    ) -> Tuple[int, int, int, int]:
        """
        Convert coordinates from letterboxed image back to original
        
        Args:
            coords: (x1, y1, x2, y2) in letterboxed image
            original_size: (height, width) of original image
            
        Returns:
            Coordinates in original image space
        """
        orig_h, orig_w = original_size
        x1, y1, x2, y2 = coords
        
        # Calculate scale and padding used
        scale = min(self.target_size / orig_h, self.target_size / orig_w)
        pad_h = (self.target_size - int(orig_h * scale)) // 2
        pad_w = (self.target_size - int(orig_w * scale)) // 2
        
        # Remove padding and rescale
        x1 = int((x1 - pad_w) / scale)
        y1 = int((y1 - pad_h) / scale)
        x2 = int((x2 - pad_w) / scale)
        y2 = int((y2 - pad_h) / scale)
        
        # Clamp to original image bounds
        x1 = max(0, min(x1, orig_w))
        y1 = max(0, min(y1, orig_h))
        x2 = max(0, min(x2, orig_w))
        y2 = max(0, min(y2, orig_h))
        
        return (x1, y1, x2, y2)
    
    def __repr__(self) -> str:
        return (
            f"ImagePreprocessor(size={self.target_size}, "
            f"aspect={self.maintain_aspect}, denoise={self.denoise}, "
            f"enhance={self.enhance_contrast})"
        )
