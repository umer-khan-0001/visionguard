"""
Core Detection Module
Handles real-time object detection for industrial safety monitoring
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union, Generator
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from loguru import logger

from visionguard.core.preprocessing import ImagePreprocessor
from visionguard.core.model_manager import ModelManager
from visionguard.utils.visualization import draw_detections


@dataclass
class DetectionResult:
    """Container for detection results"""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    center: Tuple[int, int]
    area: float
    timestamp: float
    
    def __post_init__(self):
        """Validate detection result"""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0 and 1, got {self.confidence}")
        if self.area < 0:
            raise ValueError(f"Area must be positive, got {self.area}")


class IndustrialDetector:
    """
    Main detection engine for industrial object detection
    
    Features:
    - Real-time detection with YOLO
    - Multi-stream processing
    - Customizable confidence thresholds
    - GPU/CPU support
    - Batch processing
    """
    
    # Standard PPE and safety classes
    CLASS_NAMES = {
        0: "person",
        1: "hard_hat",
        2: "no_hard_hat",
        3: "safety_vest",
        4: "no_safety_vest",
        5: "safety_goggles",
        6: "gloves",
        7: "mask",
        8: "fire",
        9: "smoke",
        10: "forklift",
        11: "spill",
        12: "warning_sign",
        13: "emergency_exit",
        14: "machinery_on",
        15: "machinery_off"
    }
    
    # Safety violation classes that trigger alerts
    VIOLATION_CLASSES = {
        "no_hard_hat": "critical",
        "no_safety_vest": "high",
        "fire": "critical",
        "smoke": "high",
        "spill": "medium"
    }
    
    def __init__(
        self,
        model_name: str = "visionguard-ppe-v8m",
        model_path: Optional[Path] = None,
        confidence: float = 0.65,
        iou_threshold: float = 0.45,
        device: str = "cuda",
        half_precision: bool = True,
        max_det: int = 300,
        enable_tracking: bool = False,
        verbose: bool = False
    ):
        """
        Initialize the industrial detector
        
        Args:
            model_name: Name of the pre-trained model
            model_path: Custom path to model weights
            confidence: Minimum confidence threshold for detections
            iou_threshold: IOU threshold for NMS
            device: Device to run inference ('cuda', 'cpu', 'mps')
            half_precision: Use FP16 for faster inference on GPU
            max_det: Maximum number of detections per image
            enable_tracking: Enable object tracking across frames
            verbose: Enable verbose logging
        """
        self.model_name = model_name
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = self._setup_device(device)
        self.half_precision = half_precision and self.device.type == "cuda"
        self.max_det = max_det
        self.enable_tracking = enable_tracking
        self.verbose = verbose
        
        # Initialize components
        self.preprocessor = ImagePreprocessor()
        self.model_manager = ModelManager()
        
        # Load model
        logger.info(f"Loading model: {model_name} on {self.device}")
        self.model = self._load_model(model_name, model_path)
        
        # Performance tracking
        self.inference_times = []
        self.total_detections = 0
        
        logger.success(f"IndustrialDetector initialized successfully")
    
    def _setup_device(self, device: str) -> torch.device:
        """Setup and validate compute device"""
        if device == "cuda" and torch.cuda.is_available():
            device_obj = torch.device("cuda")
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"CUDA Version: {torch.version.cuda}")
        elif device == "mps" and torch.backends.mps.is_available():
            device_obj = torch.device("mps")
            logger.info("Using Apple Metal Performance Shaders")
        else:
            device_obj = torch.device("cpu")
            logger.warning("GPU not available, using CPU (expect slower performance)")
        
        return device_obj
    
    def _load_model(self, model_name: str, model_path: Optional[Path] = None) -> YOLO:
        """Load YOLO model with caching"""
        if model_path:
            model = YOLO(str(model_path))
        else:
            # Try to load from model manager cache
            cached_path = self.model_manager.get_model(model_name)
            if cached_path:
                model = YOLO(str(cached_path))
            else:
                # Download and cache model
                logger.info(f"Downloading model: {model_name}")
                model = YOLO(f"{model_name}.pt")
                self.model_manager.cache_model(model_name, model)
        
        # Move to device and optimize
        model.to(self.device)
        
        if self.half_precision:
            model.half()
            logger.info("Using FP16 precision for faster inference")
        
        return model
    
    def detect_image(
        self,
        image: Union[str, Path, np.ndarray],
        visualize: bool = False,
        save_path: Optional[Path] = None
    ) -> List[DetectionResult]:
        """
        Detect objects in a single image
        
        Args:
            image: Path to image file or numpy array
            visualize: Draw detections on image
            save_path: Path to save visualized image
            
        Returns:
            List of DetectionResult objects
        """
        # Load and preprocess image
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"Failed to load image: {image}")
        else:
            img = image.copy()
        
        # Preprocess
        processed = self.preprocessor.preprocess(img)
        
        # Run inference
        start_time = time.time()
        results = self.model.predict(
            processed,
            conf=self.confidence,
            iou=self.iou_threshold,
            max_det=self.max_det,
            device=self.device,
            half=self.half_precision,
            verbose=self.verbose
        )[0]
        inference_time = time.time() - start_time
        
        # Parse results
        detections = self._parse_results(results, inference_time)
        
        # Visualize if requested
        if visualize or save_path:
            annotated = draw_detections(img, detections)
            if save_path:
                cv2.imwrite(str(save_path), annotated)
            if visualize:
                cv2.imshow("VisionGuard Detection", annotated)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        
        self.total_detections += len(detections)
        logger.debug(f"Detected {len(detections)} objects in {inference_time*1000:.1f}ms")
        
        return detections
    
    def detect_batch(
        self,
        images: List[Union[str, Path, np.ndarray]],
        batch_size: int = 16
    ) -> List[List[DetectionResult]]:
        """
        Process multiple images in batches for efficiency
        
        Args:
            images: List of image paths or arrays
            batch_size: Number of images to process simultaneously
            
        Returns:
            List of detection results for each image
        """
        all_results = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            
            # Load and preprocess batch
            processed_batch = []
            for img in batch:
                if isinstance(img, (str, Path)):
                    img_array = cv2.imread(str(img))
                else:
                    img_array = img
                processed_batch.append(self.preprocessor.preprocess(img_array))
            
            # Run batch inference
            start_time = time.time()
            results = self.model.predict(
                processed_batch,
                conf=self.confidence,
                iou=self.iou_threshold,
                max_det=self.max_det,
                device=self.device,
                half=self.half_precision,
                verbose=self.verbose
            )
            inference_time = time.time() - start_time
            
            # Parse all results
            for result in results:
                detections = self._parse_results(result, inference_time / len(batch))
                all_results.append(detections)
        
        logger.info(f"Batch processed {len(images)} images")
        return all_results
    
    def detect_stream(
        self,
        stream_url: str,
        skip_frames: int = 0,
        max_frames: Optional[int] = None
    ) -> Generator[Tuple[np.ndarray, List[DetectionResult]], None, None]:
        """
        Process video stream in real-time
        
        Args:
            stream_url: RTSP URL, webcam index (0), or video file path
            skip_frames: Number of frames to skip between detections
            max_frames: Maximum number of frames to process (None for unlimited)
            
        Yields:
            Tuple of (frame, detections)
        """
        # Open video stream
        try:
            # Try as integer for webcam
            source = int(stream_url)
        except ValueError:
            # Use as string for RTSP or file path
            source = stream_url
        
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open stream: {stream_url}")
        
        # Get stream info
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"Stream opened: {width}x{height} @ {fps:.1f}FPS")
        
        frame_count = 0
        processed_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Stream ended or failed to read frame")
                    break
                
                frame_count += 1
                
                # Skip frames if requested
                if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
                    continue
                
                # Process frame
                detections = self.detect_image(frame)
                processed_count += 1
                
                yield frame, detections
                
                # Check max frames limit
                if max_frames and processed_count >= max_frames:
                    logger.info(f"Reached max frames limit: {max_frames}")
                    break
                    
        finally:
            cap.release()
            logger.info(f"Stream processing completed. Frames: {frame_count}, Processed: {processed_count}")
    
    def _parse_results(self, results, inference_time: float) -> List[DetectionResult]:
        """Parse YOLO results into DetectionResult objects"""
        detections = []
        timestamp = time.time()
        
        self.inference_times.append(inference_time)
        
        # Extract boxes, confidences, and class IDs
        boxes = results.boxes
        
        if boxes is None or len(boxes) == 0:
            return detections
        
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            # Get class and confidence
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            # Calculate center and area
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            area = (x2 - x1) * (y2 - y1)
            
            # Get class name
            class_name = self.CLASS_NAMES.get(class_id, f"class_{class_id}")
            
            detection = DetectionResult(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                center=(center_x, center_y),
                area=area,
                timestamp=timestamp
            )
            
            detections.append(detection)
        
        return detections
    
    def check_violations(self, detections: List[DetectionResult]) -> List[dict]:
        """
        Check for safety violations in detections
        
        Args:
            detections: List of detections to check
            
        Returns:
            List of violation records
        """
        violations = []
        
        for detection in detections:
            if detection.class_name in self.VIOLATION_CLASSES:
                violation = {
                    "type": detection.class_name,
                    "severity": self.VIOLATION_CLASSES[detection.class_name],
                    "confidence": detection.confidence,
                    "location": detection.center,
                    "bbox": detection.bbox,
                    "timestamp": detection.timestamp
                }
                violations.append(violation)
                
                logger.warning(
                    f"VIOLATION DETECTED: {detection.class_name} "
                    f"(severity: {violation['severity']}, "
                    f"confidence: {detection.confidence:.2f})"
                )
        
        return violations
    
    def get_performance_stats(self) -> dict:
        """Get performance statistics"""
        if not self.inference_times:
            return {}
        
        times_ms = np.array(self.inference_times) * 1000
        
        return {
            "total_detections": self.total_detections,
            "total_inferences": len(self.inference_times),
            "avg_inference_time_ms": float(np.mean(times_ms)),
            "min_inference_time_ms": float(np.min(times_ms)),
            "max_inference_time_ms": float(np.max(times_ms)),
            "std_inference_time_ms": float(np.std(times_ms)),
            "avg_fps": 1000.0 / float(np.mean(times_ms)) if np.mean(times_ms) > 0 else 0,
            "device": str(self.device),
            "half_precision": self.half_precision
        }
    
    def reset_stats(self):
        """Reset performance statistics"""
        self.inference_times = []
        self.total_detections = 0
        logger.info("Performance statistics reset")
    
    def __repr__(self) -> str:
        return (
            f"IndustrialDetector(model={self.model_name}, "
            f"device={self.device}, confidence={self.confidence})"
        )
