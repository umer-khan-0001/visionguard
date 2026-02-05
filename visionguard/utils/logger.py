"""
Logging Configuration Module
Setup structured logging with Loguru
"""

import sys
from pathlib import Path
from loguru import logger

from visionguard.utils.config import Config


def setup_logging(config: Config = None):
    """
    Configure logging for VisionGuard
    
    Args:
        config: Configuration instance
    """
    if config is None:
        config = Config()
    
    # Remove default handler
    logger.remove()
    
    # Get configuration
    log_level = config.get("log_level", "INFO")
    log_file = config.get("log_file", "logs/visionguard.log")
    log_rotation = config.get("log_rotation", "10 MB")
    log_retention = config.get("log_retention", "30 days")
    
    # Console handler
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
        colorize=True
    )
    
    # File handler
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=log_level,
        rotation=log_rotation,
        retention=log_retention,
        compression="zip"
    )
    
    logger.info(f"Logging initialized: level={log_level}, file={log_file}")


# Initialize logging on module import
setup_logging()
