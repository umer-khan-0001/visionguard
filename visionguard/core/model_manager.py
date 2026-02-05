"""
Model Manager Module
Handles model loading, caching, and version management
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional
import requests
from loguru import logger
import torch


class ModelManager:
    """
    Manages YOLO model downloads, caching, and version control
    
    Features:
    - Automatic model downloading
    - Local caching to avoid re-downloads
    - Version management
    - Checksum verification
    - Model metadata tracking
    """
    
    # Pre-trained model registry
    MODEL_REGISTRY = {
        "visionguard-ppe-v8n": {
            "url": "https://storage.visionguard.io/models/vg-ppe-nano-v8.pt",
            "size_mb": 6.5,
            "classes": 16,
            "description": "Nano PPE detector - fastest inference",
            "checksum": "a1b2c3d4e5f6"
        },
        "visionguard-ppe-v8s": {
            "url": "https://storage.visionguard.io/models/vg-ppe-small-v8.pt",
            "size_mb": 22,
            "classes": 16,
            "description": "Small PPE detector - balanced speed/accuracy",
            "checksum": "b2c3d4e5f6g7"
        },
        "visionguard-ppe-v8m": {
            "url": "https://storage.visionguard.io/models/vg-ppe-medium-v8.pt",
            "size_mb": 52,
            "classes": 16,
            "description": "Medium PPE detector - recommended for production",
            "checksum": "c3d4e5f6g7h8"
        },
        "visionguard-ppe-v8l": {
            "url": "https://storage.visionguard.io/models/vg-ppe-large-v8.pt",
            "size_mb": 88,
            "classes": 16,
            "description": "Large PPE detector - highest accuracy",
            "checksum": "d4e5f6g7h8i9"
        },
        "visionguard-hazard-v8m": {
            "url": "https://storage.visionguard.io/models/vg-hazard-medium-v8.pt",
            "size_mb": 54,
            "classes": 12,
            "description": "Hazard detection (fire, smoke, spills)",
            "checksum": "e5f6g7h8i9j0"
        },
        "visionguard-equipment-v8m": {
            "url": "https://storage.visionguard.io/models/vg-equipment-medium-v8.pt",
            "size_mb": 50,
            "classes": 20,
            "description": "Industrial equipment detector",
            "checksum": "f6g7h8i9j0k1"
        }
    }
    
    def __init__(self, cache_dir: Optional[Path] = None):
        """
        Initialize ModelManager
        
        Args:
            cache_dir: Directory to cache downloaded models
        """
        self.cache_dir = cache_dir or Path.home() / ".visionguard" / "models"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.metadata_file = self.cache_dir / "metadata.json"
        self.metadata = self._load_metadata()
        
        logger.info(f"Model cache directory: {self.cache_dir}")
    
    def _load_metadata(self) -> Dict:
        """Load cached model metadata"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self):
        """Save model metadata to disk"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def get_model(self, model_name: str) -> Optional[Path]:
        """
        Get model from cache or download if not available
        
        Args:
            model_name: Name of the model
            
        Returns:
            Path to model file or None if not found
        """
        if model_name not in self.MODEL_REGISTRY:
            logger.error(f"Unknown model: {model_name}")
            logger.info(f"Available models: {list(self.MODEL_REGISTRY.keys())}")
            return None
        
        model_path = self.cache_dir / f"{model_name}.pt"
        
        # Check if already cached
        if model_path.exists():
            logger.debug(f"Model found in cache: {model_path}")
            
            # Verify checksum if available
            if self._verify_checksum(model_path, model_name):
                return model_path
            else:
                logger.warning(f"Checksum mismatch for {model_name}, re-downloading...")
                model_path.unlink()
        
        # Download model
        return self.download_model(model_name)
    
    def download_model(self, model_name: str) -> Optional[Path]:
        """
        Download model from remote storage
        
        Args:
            model_name: Name of the model to download
            
        Returns:
            Path to downloaded model
        """
        if model_name not in self.MODEL_REGISTRY:
            logger.error(f"Unknown model: {model_name}")
            return None
        
        model_info = self.MODEL_REGISTRY[model_name]
        url = model_info["url"]
        model_path = self.cache_dir / f"{model_name}.pt"
        
        logger.info(f"Downloading {model_name} ({model_info['size_mb']}MB)...")
        logger.info(f"Description: {model_info['description']}")
        
        try:
            # Download with progress
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(model_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        
                        if total_size > 0:
                            progress = (downloaded / total_size) * 100
                            logger.debug(f"Download progress: {progress:.1f}%")
            
            logger.success(f"Model downloaded successfully: {model_path}")
            
            # Update metadata
            self.metadata[model_name] = {
                "path": str(model_path),
                "size_bytes": model_path.stat().st_size,
                "downloaded_at": str(Path.ctime(model_path)),
                **model_info
            }
            self._save_metadata()
            
            return model_path
            
        except requests.RequestException as e:
            logger.error(f"Failed to download model: {e}")
            if model_path.exists():
                model_path.unlink()
            return None
    
    def _verify_checksum(self, model_path: Path, model_name: str) -> bool:
        """Verify model file checksum"""
        if model_name not in self.MODEL_REGISTRY:
            return False
        
        expected_checksum = self.MODEL_REGISTRY[model_name].get("checksum")
        if not expected_checksum:
            return True  # Skip verification if no checksum provided
        
        # Calculate file checksum
        sha256_hash = hashlib.sha256()
        with open(model_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        
        actual_checksum = sha256_hash.hexdigest()[:12]
        
        return actual_checksum == expected_checksum
    
    def cache_model(self, model_name: str, model) -> Path:
        """
        Cache a model to disk
        
        Args:
            model_name: Name to save model under
            model: YOLO model instance
            
        Returns:
            Path where model was saved
        """
        model_path = self.cache_dir / f"{model_name}.pt"
        
        # Save model weights
        if hasattr(model, 'save'):
            model.save(str(model_path))
        else:
            torch.save(model.state_dict(), model_path)
        
        logger.info(f"Model cached: {model_path}")
        
        # Update metadata
        self.metadata[model_name] = {
            "path": str(model_path),
            "size_bytes": model_path.stat().st_size,
            "cached_at": str(Path.ctime(model_path)),
            "custom": True
        }
        self._save_metadata()
        
        return model_path
    
    def list_models(self) -> Dict:
        """List all available models"""
        models = {}
        
        # Add registry models
        for name, info in self.MODEL_REGISTRY.items():
            cached = (self.cache_dir / f"{name}.pt").exists()
            models[name] = {
                **info,
                "cached": cached,
                "type": "registry"
            }
        
        # Add custom cached models
        for name, info in self.metadata.items():
            if info.get("custom") and name not in models:
                models[name] = {
                    **info,
                    "cached": True,
                    "type": "custom"
                }
        
        return models
    
    def clear_cache(self, model_name: Optional[str] = None):
        """
        Clear model cache
        
        Args:
            model_name: Specific model to remove, or None to clear all
        """
        if model_name:
            model_path = self.cache_dir / f"{model_name}.pt"
            if model_path.exists():
                model_path.unlink()
                logger.info(f"Cleared cache for: {model_name}")
                
                if model_name in self.metadata:
                    del self.metadata[model_name]
                    self._save_metadata()
        else:
            # Clear all cached models
            for model_file in self.cache_dir.glob("*.pt"):
                model_file.unlink()
            
            self.metadata = {}
            self._save_metadata()
            
            logger.info("Cleared all model cache")
    
    def get_model_info(self, model_name: str) -> Optional[Dict]:
        """Get information about a model"""
        if model_name in self.MODEL_REGISTRY:
            info = self.MODEL_REGISTRY[model_name].copy()
            info["cached"] = (self.cache_dir / f"{model_name}.pt").exists()
            info["type"] = "registry"
            return info
        elif model_name in self.metadata:
            return self.metadata[model_name]
        else:
            return None
    
    def __repr__(self) -> str:
        cached_count = len(list(self.cache_dir.glob("*.pt")))
        return f"ModelManager(cache_dir={self.cache_dir}, cached_models={cached_count})"
