"""
Configuration Management Module
Centralized configuration using environment variables and YAML
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from dotenv import load_dotenv
from loguru import logger


class Config:
    """
    Configuration manager for VisionGuard
    
    Loads configuration from:
    1. Environment variables (.env file)
    2. YAML configuration files
    3. Default values
    """
    
    def __init__(self, config_file: Optional[Path] = None, env_file: Optional[Path] = None):
        """
        Initialize configuration
        
        Args:
            config_file: Path to YAML configuration file
            env_file: Path to .env file
        """
        # Load environment variables
        env_path = env_file or Path(".env")
        if env_path.exists():
            load_dotenv(env_path)
            logger.info(f"Loaded environment from: {env_path}")
        
        # Load YAML config if provided
        self.yaml_config = {}
        if config_file and config_file.exists():
            with open(config_file, 'r') as f:
                self.yaml_config = yaml.safe_load(f) or {}
            logger.info(f"Loaded config from: {config_file}")
        
        # Default configuration
        self.defaults = {
            # Model settings
            "model_name": "visionguard-ppe-v8m",
            "model_path": "models/",
            "confidence_threshold": 0.65,
            "iou_threshold": 0.45,
            "device": "cuda",
            
            # API settings
            "api_host": "0.0.0.0",
            "api_port": 8000,
            "api_workers": 4,
            "cors_origins": ["*"],
            "max_upload_size": 10 * 1024 * 1024,  # 10MB
            
            # Streaming settings
            "stream_fps": 30,
            "stream_buffer_size": 100,
            
            # Alert settings
            "alert_enabled": True,
            "alert_cooldown": 300,
            
            # Logging
            "log_level": "INFO",
            "log_file": "logs/visionguard.log",
            
            # Performance
            "max_batch_size": 16,
            "num_workers": 4,
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value
        
        Priority: Environment variable > YAML config > Default value
        
        Args:
            key: Configuration key
            default: Default value if not found
            
        Returns:
            Configuration value
        """
        # Convert key to uppercase for env vars
        env_key = key.upper()
        
        # Check environment variable first
        env_value = os.getenv(env_key)
        if env_value is not None:
            return self._parse_value(env_value)
        
        # Check YAML config
        if key in self.yaml_config:
            return self.yaml_config[key]
        
        # Check defaults
        if key in self.defaults:
            return self.defaults[key]
        
        # Return provided default
        return default
    
    def _parse_value(self, value: str) -> Any:
        """Parse environment variable value to appropriate type"""
        # Boolean
        if value.lower() in ('true', 'yes', '1'):
            return True
        if value.lower() in ('false', 'no', '0'):
            return False
        
        # Number
        try:
            if '.' in value:
                return float(value)
            return int(value)
        except ValueError:
            pass
        
        # String
        return value
    
    def set(self, key: str, value: Any):
        """Set configuration value in YAML config"""
        self.yaml_config[key] = value
    
    def save(self, config_file: Path):
        """Save current configuration to YAML file"""
        with open(config_file, 'w') as f:
            yaml.dump(self.yaml_config, f, default_flow_style=False)
        logger.info(f"Configuration saved to: {config_file}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Export all configuration as dictionary"""
        config = self.defaults.copy()
        config.update(self.yaml_config)
        
        # Override with environment variables
        for key in config.keys():
            env_value = os.getenv(key.upper())
            if env_value is not None:
                config[key] = self._parse_value(env_value)
        
        return config
    
    def __repr__(self) -> str:
        return f"Config(keys={len(self.to_dict())})"
