"""
Model Export Utilities
Export models to various production formats
"""

from pathlib import Path
from typing import Optional
import torch
from ultralytics import YOLO
from loguru import logger


class ModelExporter:
    """
    Export YOLO models to production formats
    
    Supported formats:
    - ONNX: Cross-platform inference
    - TensorRT: NVIDIA GPU optimization
    - CoreML: iOS deployment
    - TFLite: Mobile/edge deployment
    - OpenVINO: Intel hardware optimization
    """
    
    def __init__(self, model_path: Path):
        """
        Initialize exporter
        
        Args:
            model_path: Path to trained model
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = YOLO(str(model_path))
        logger.info(f"Model loaded for export: {model_path}")
    
    def to_onnx(
        self,
        output_path: Optional[Path] = None,
        optimize: bool = True,
        simplify: bool = True,
        dynamic: bool = False,
        opset: int = 12
    ) -> Path:
        """
        Export to ONNX format
        
        Args:
            output_path: Output file path
            optimize: Optimize for inference
            simplify: Simplify ONNX graph
            dynamic: Enable dynamic input shapes
            opset: ONNX opset version
            
        Returns:
            Path to exported model
        """
        logger.info("Exporting to ONNX...")
        
        export_path = self.model.export(
            format="onnx",
            optimize=optimize,
            simplify=simplify,
            dynamic=dynamic,
            opset=opset
        )
        
        exported = Path(export_path)
        
        if output_path:
            exported = exported.rename(output_path)
        
        logger.success(f"ONNX export completed: {exported}")
        return exported
    
    def to_tensorrt(
        self,
        output_path: Optional[Path] = None,
        precision: str = "fp16",
        workspace: int = 4
    ) -> Path:
        """
        Export to TensorRT format
        
        Args:
            output_path: Output file path
            precision: Precision mode (fp32, fp16, int8)
            workspace: Workspace size in GB
            
        Returns:
            Path to exported model
        """
        logger.info(f"Exporting to TensorRT (precision={precision})...")
        
        export_path = self.model.export(
            format="engine",
            half=(precision == "fp16"),
            int8=(precision == "int8"),
            workspace=workspace
        )
        
        exported = Path(export_path)
        
        if output_path:
            exported = exported.rename(output_path)
        
        logger.success(f"TensorRT export completed: {exported}")
        return exported
    
    def to_coreml(
        self,
        output_path: Optional[Path] = None,
        nms: bool = True
    ) -> Path:
        """Export to CoreML format for iOS"""
        logger.info("Exporting to CoreML...")
        
        export_path = self.model.export(
            format="coreml",
            nms=nms
        )
        
        exported = Path(export_path)
        
        if output_path:
            exported = exported.rename(output_path)
        
        logger.success(f"CoreML export completed: {exported}")
        return exported
    
    def to_tflite(
        self,
        output_path: Optional[Path] = None,
        int8: bool = False
    ) -> Path:
        """Export to TensorFlow Lite for mobile"""
        logger.info("Exporting to TFLite...")
        
        export_path = self.model.export(
            format="tflite",
            int8=int8
        )
        
        exported = Path(export_path)
        
        if output_path:
            exported = exported.rename(output_path)
        
        logger.success(f"TFLite export completed: {exported}")
        return exported
    
    def to_openvino(
        self,
        output_path: Optional[Path] = None,
        half: bool = True
    ) -> Path:
        """Export to OpenVINO format for Intel hardware"""
        logger.info("Exporting to OpenVINO...")
        
        export_path = self.model.export(
            format="openvino",
            half=half
        )
        
        exported = Path(export_path)
        
        if output_path:
            exported = exported.rename(output_path)
        
        logger.success(f"OpenVINO export completed: {exported}")
        return exported
