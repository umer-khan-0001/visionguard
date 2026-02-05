"""
VisionGuard Core Package
Industrial Object Detection System
"""

__version__ = "1.0.0"
__author__ = "Umer Khan"
__license__ = "MIT"

from visionguard.core.detector import IndustrialDetector, DetectionResult
from visionguard.core.model_manager import ModelManager

__all__ = [
    "IndustrialDetector",
    "DetectionResult",
    "ModelManager",
]
