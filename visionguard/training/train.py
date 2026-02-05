"""
Training Module
Handles model training, fine-tuning, and evaluation
"""

import shutil
from pathlib import Path
from typing import Optional, Dict, List
import yaml
import torch
from ultralytics import YOLO
from loguru import logger

from visionguard.training.dataset import IndustrialDataset
from visionguard.training.augmentation import AugmentationPipeline
from visionguard.training.metrics import MetricsCalculator


class ModelTrainer:
    """
    Training orchestrator for industrial object detection models
    
    Features:
    - Custom dataset training
    - Hyperparameter optimization
    - Transfer learning from pre-trained weights
    - Automatic augmentation
    - Early stopping
    - Model checkpointing
    - TensorBoard integration
    """
    
    def __init__(
        self,
        model_size: str = "yolov8m",
        dataset_path: Path = None,
        project_name: str = "visionguard-training",
        output_dir: Optional[Path] = None
    ):
        """
        Initialize trainer
        
        Args:
            model_size: YOLO model size (n, s, m, l, x)
            dataset_path: Path to training dataset
            project_name: Name for this training project
            output_dir: Directory for training outputs
        """
        self.model_size = model_size
        self.dataset_path = Path(dataset_path) if dataset_path else None
        self.project_name = project_name
        self.output_dir = output_dir or Path("runs") / "train"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        self.model = YOLO(f"{model_size}.pt")
        
        # Training state
        self.training_results = None
        self.best_model_path = None
        
        logger.info(f"ModelTrainer initialized with {model_size}")
    
    def prepare_dataset(
        self,
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1
    ) -> Dict[str, Path]:
        """
        Prepare and split dataset
        
        Args:
            train_split: Fraction for training
            val_split: Fraction for validation
            test_split: Fraction for testing
            
        Returns:
            Dictionary with paths to train/val/test splits
        """
        if not self.dataset_path:
            raise ValueError("Dataset path not set")
        
        logger.info("Preparing dataset...")
        
        dataset = IndustrialDataset(self.dataset_path)
        splits = dataset.split_dataset(
            train=train_split,
            val=val_split,
            test=test_split
        )
        
        logger.success(f"Dataset prepared: {len(splits)} splits")
        return splits
    
    def train(
        self,
        epochs: int = 100,
        batch_size: int = 16,
        image_size: int = 640,
        learning_rate: float = 0.01,
        augmentation: str = "medium",
        early_stopping: bool = True,
        patience: int = 10,
        save_best: bool = True,
        resume: bool = False,
        device: str = "cuda",
        workers: int = 8,
        pretrained: bool = True,
        **kwargs
    ) -> Dict:
        """
        Train the model
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
            image_size: Input image size
            learning_rate: Initial learning rate
            augmentation: Augmentation level (light, medium, heavy)
            early_stopping: Enable early stopping
            patience: Early stopping patience
            save_best: Save best model checkpoint
            resume: Resume from last checkpoint
            device: Training device
            workers: Number of data loading workers
            pretrained: Use pretrained weights
            **kwargs: Additional YOLO training arguments
            
        Returns:
            Training results dictionary
        """
        logger.info(f"Starting training for {epochs} epochs...")
        logger.info(f"Batch size: {batch_size}, Image size: {image_size}")
        logger.info(f"Device: {device}, Workers: {workers}")
        
        # Setup augmentation
        aug_config = self._get_augmentation_config(augmentation)
        
        # Prepare training arguments
        train_args = {
            "data": str(self.dataset_path / "data.yaml"),
            "epochs": epochs,
            "batch": batch_size,
            "imgsz": image_size,
            "lr0": learning_rate,
            "patience": patience if early_stopping else epochs,
            "save": save_best,
            "device": device,
            "workers": workers,
            "pretrained": pretrained,
            "project": str(self.output_dir),
            "name": self.project_name,
            "exist_ok": resume,
            "resume": resume,
            "verbose": True,
            **aug_config,
            **kwargs
        }
        
        # Train model
        try:
            self.training_results = self.model.train(**train_args)
            
            # Get best model path
            self.best_model_path = self.output_dir / self.project_name / "weights" / "best.pt"
            
            logger.success(f"Training completed successfully!")
            logger.info(f"Best model saved to: {self.best_model_path}")
            
            return self._format_results()
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def _get_augmentation_config(self, level: str) -> Dict:
        """Get augmentation configuration based on level"""
        configs = {
            "light": {
                "hsv_h": 0.01,
                "hsv_s": 0.5,
                "hsv_v": 0.3,
                "degrees": 5.0,
                "translate": 0.1,
                "scale": 0.3,
                "shear": 0.0,
                "perspective": 0.0,
                "flipud": 0.0,
                "fliplr": 0.5,
                "mosaic": 0.0,
                "mixup": 0.0
            },
            "medium": {
                "hsv_h": 0.015,
                "hsv_s": 0.7,
                "hsv_v": 0.4,
                "degrees": 10.0,
                "translate": 0.1,
                "scale": 0.5,
                "shear": 2.0,
                "perspective": 0.0,
                "flipud": 0.0,
                "fliplr": 0.5,
                "mosaic": 0.5,
                "mixup": 0.0
            },
            "heavy": {
                "hsv_h": 0.02,
                "hsv_s": 0.9,
                "hsv_v": 0.5,
                "degrees": 15.0,
                "translate": 0.2,
                "scale": 0.9,
                "shear": 5.0,
                "perspective": 0.0005,
                "flipud": 0.0,
                "fliplr": 0.5,
                "mosaic": 1.0,
                "mixup": 0.15
            }
        }
        
        return configs.get(level, configs["medium"])
    
    def _format_results(self) -> Dict:
        """Format training results"""
        if not self.training_results:
            return {}
        
        results = self.training_results.results_dict
        
        return {
            "final_epoch": results.get("epoch", 0),
            "train_loss": results.get("train/box_loss", 0),
            "val_loss": results.get("val/box_loss", 0),
            "map50": results.get("metrics/mAP50", 0),
            "map50_95": results.get("metrics/mAP50-95", 0),
            "precision": results.get("metrics/precision", 0),
            "recall": results.get("metrics/recall", 0),
            "best_model": str(self.best_model_path)
        }
    
    def validate(self, data_yaml: Optional[Path] = None) -> Dict:
        """
        Validate model on test set
        
        Args:
            data_yaml: Path to data configuration
            
        Returns:
            Validation metrics
        """
        data_path = data_yaml or self.dataset_path / "data.yaml"
        
        logger.info("Running validation...")
        
        results = self.model.val(data=str(data_path))
        
        metrics = {
            "map50": results.box.map50,
            "map50_95": results.box.map,
            "precision": results.box.mp,
            "recall": results.box.mr,
            "fitness": results.fitness
        }
        
        logger.info(f"Validation mAP@50: {metrics['map50']:.3f}")
        logger.info(f"Validation mAP@50-95: {metrics['map50_95']:.3f}")
        
        return metrics
    
    def export(
        self,
        format: str = "onnx",
        optimize: bool = True,
        half: bool = False,
        simplify: bool = True
    ) -> Path:
        """
        Export model to production format
        
        Args:
            format: Export format (onnx, tensorrt, coreml, etc.)
            optimize: Optimize for inference
            half: Use FP16 precision
            simplify: Simplify ONNX model
            
        Returns:
            Path to exported model
        """
        if not self.best_model_path:
            raise ValueError("No trained model available for export")
        
        logger.info(f"Exporting model to {format}...")
        
        export_args = {
            "format": format,
            "optimize": optimize,
            "half": half
        }
        
        if format == "onnx":
            export_args["simplify"] = simplify
        
        exported_path = self.model.export(**export_args)
        
        logger.success(f"Model exported to: {exported_path}")
        return Path(exported_path)
    
    def hyperparameter_tune(
        self,
        iterations: int = 30,
        use_ray: bool = False
    ) -> Dict:
        """
        Perform hyperparameter tuning
        
        Args:
            iterations: Number of tuning iterations
            use_ray: Use Ray Tune for distributed tuning
            
        Returns:
            Best hyperparameters
        """
        logger.info(f"Starting hyperparameter tuning ({iterations} iterations)...")
        
        results = self.model.tune(
            data=str(self.dataset_path / "data.yaml"),
            iterations=iterations,
            use_ray=use_ray
        )
        
        logger.success("Hyperparameter tuning completed")
        return results
    
    def resume_training(self) -> Dict:
        """Resume training from last checkpoint"""
        logger.info("Resuming training from checkpoint...")
        return self.train(resume=True)
    
    def __repr__(self) -> str:
        return f"ModelTrainer(model={self.model_size}, project={self.project_name})"
