"""Core module initialization"""

from visionguard.core.detector import IndustrialDetector, DetectionResult
from visionguard.core.model_manager import ModelManager
from visionguard.core.preprocessing import ImagePreprocessor

__all__ = [
    "IndustrialDetector",
    "DetectionResult",
    "ModelManager",
    "ImagePreprocessor",
]
