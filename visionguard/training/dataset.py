"""
Dataset Management Module
Handles dataset loading, organization, and splitting
"""

import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import yaml
from loguru import logger


class IndustrialDataset:
    """
    Dataset manager for industrial object detection
    
    Supports:
    - YOLO format datasets
    - COCO format conversion
    - Train/val/test splitting
    - Class balancing
    - Dataset statistics
    """
    
    def __init__(self, dataset_path: Path):
        """
        Initialize dataset
        
        Args:
            dataset_path: Root path to dataset
        """
        self.dataset_path = Path(dataset_path)
        self.images_path = self.dataset_path / "images"
        self.labels_path = self.dataset_path / "labels"
        
        if not self.dataset_path.exists():
            raise ValueError(f"Dataset path does not exist: {dataset_path}")
        
        self.class_names = self._load_class_names()
        self.image_files = self._discover_images()
        
        logger.info(f"Dataset loaded: {len(self.image_files)} images")
    
    def _load_class_names(self) -> List[str]:
        """Load class names from yaml file"""
        yaml_file = self.dataset_path / "data.yaml"
        
        if yaml_file.exists():
            with open(yaml_file, 'r') as f:
                data = yaml.safe_load(f)
                return data.get('names', [])
        
        return []
    
    def _discover_images(self) -> List[Path]:
        """Discover all image files in dataset"""
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_files = []
        
        for ext in extensions:
            image_files.extend(self.images_path.rglob(ext))
        
        return sorted(image_files)
    
    def split_dataset(
        self,
        train: float = 0.8,
        val: float = 0.1,
        test: float = 0.1,
        shuffle: bool = True,
        seed: int = 42
    ) -> Dict[str, Path]:
        """
        Split dataset into train/val/test
        
        Args:
            train: Training set fraction
            val: Validation set fraction
            test: Test set fraction
            shuffle: Shuffle before splitting
            seed: Random seed for reproducibility
            
        Returns:
            Dictionary with paths to each split
        """
        if abs(train + val + test - 1.0) > 0.001:
            raise ValueError("Split fractions must sum to 1.0")
        
        if shuffle:
            random.seed(seed)
            random.shuffle(self.image_files)
        
        total = len(self.image_files)
        train_end = int(total * train)
        val_end = train_end + int(total * val)
        
        train_files = self.image_files[:train_end]
        val_files = self.image_files[train_end:val_end]
        test_files = self.image_files[val_end:]
        
        # Create split directories
        splits = {}
        for split_name, files in [
            ('train', train_files),
            ('val', val_files),
            ('test', test_files)
        ]:
            split_path = self.dataset_path / split_name
            self._create_split(split_path, files)
            splits[split_name] = split_path
        
        logger.info(
            f"Dataset split: train={len(train_files)}, "
            f"val={len(val_files)}, test={len(test_files)}"
        )
        
        return splits
    
    def _create_split(self, split_path: Path, image_files: List[Path]):
        """Create a dataset split with images and labels"""
        images_dir = split_path / "images"
        labels_dir = split_path / "labels"
        
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path in image_files:
            # Copy image
            shutil.copy2(img_path, images_dir / img_path.name)
            
            # Copy corresponding label
            label_path = self.labels_path / f"{img_path.stem}.txt"
            if label_path.exists():
                shutil.copy2(label_path, labels_dir / label_path.name)
    
    def get_statistics(self) -> Dict:
        """Get dataset statistics"""
        class_counts = {name: 0 for name in self.class_names}
        total_objects = 0
        
        for label_file in self.labels_path.glob("*.txt"):
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        if 0 <= class_id < len(self.class_names):
                            class_counts[self.class_names[class_id]] += 1
                            total_objects += 1
        
        return {
            "total_images": len(self.image_files),
            "total_objects": total_objects,
            "class_distribution": class_counts,
            "avg_objects_per_image": total_objects / len(self.image_files) if self.image_files else 0
        }
