"""
FastAPI Main Application
REST API for VisionGuard detection service
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import cv2
import numpy as np
from pathlib import Path
import tempfile
from loguru import logger

from visionguard.core.detector import IndustrialDetector
from visionguard.api.routes import router
from visionguard.utils.config import Config

# Load configuration
config = Config()

# Create FastAPI app
app = FastAPI(
    title="VisionGuard API",
    description="Industrial Object Detection & Safety Monitoring API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get("cors_origins", ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize detector
detector = IndustrialDetector(
    model_name=config.get("model_name", "visionguard-ppe-v8m"),
    confidence=config.get("confidence_threshold", 0.65),
    device=config.get("device", "cuda")
)

# Include routers
app.include_router(router, prefix="/api/v1")


# Pydantic models
class DetectionRequest(BaseModel):
    confidence: Optional[float] = 0.65
    visualize: bool = False


class DetectionResponse(BaseModel):
    detections: List[dict]
    inference_time_ms: float
    violations: List[dict]


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "VisionGuard API",
        "version": "1.0.0",
        "status": "operational",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "detect": "/api/v1/detect"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    stats = detector.get_performance_stats()
    return {
        "status": "healthy",
        "model": detector.model_name,
        "device": str(detector.device),
        "stats": stats
    }


@app.post("/detect", response_model=DetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    confidence: float = 0.65
):
    """
    Detect objects in uploaded image
    
    Args:
        file: Image file to process
        confidence: Confidence threshold
        
    Returns:
        Detection results with violations
    """
    try:
        # Read uploaded file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Update confidence if different
        original_confidence = detector.confidence
        detector.confidence = confidence
        
        # Run detection
        import time
        start_time = time.time()
        detections = detector.detect_image(image)
        inference_time = (time.time() - start_time) * 1000
        
        # Restore original confidence
        detector.confidence = original_confidence
        
        # Check for violations
        violations = detector.check_violations(detections)
        
        # Format response
        detection_list = [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": float(d.confidence),
                "bbox": d.bbox,
                "center": d.center,
                "area": float(d.area)
            }
            for d in detections
        ]
        
        logger.info(f"Processed image: {len(detections)} detections, {len(violations)} violations")
        
        return DetectionResponse(
            detections=detection_list,
            inference_time_ms=inference_time,
            violations=violations
        )
        
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect/batch")
async def detect_batch(
    files: List[UploadFile] = File(...),
    confidence: float = 0.65
):
    """Batch detection for multiple images"""
    results = []
    
    for file in files:
        try:
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is not None:
                detector.confidence = confidence
                detections = detector.detect_image(image)
                
                results.append({
                    "filename": file.filename,
                    "detections": len(detections),
                    "success": True
                })
            else:
                results.append({
                    "filename": file.filename,
                    "error": "Invalid image",
                    "success": False
                })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e),
                "success": False
            })
    
    return {"results": results, "total": len(files), "successful": sum(1 for r in results if r["success"])}


@app.get("/models")
async def list_models():
    """List available models"""
    from visionguard.core.model_manager import ModelManager
    
    manager = ModelManager()
    models = manager.list_models()
    
    return {"models": models}


@app.get("/stats")
async def get_stats():
    """Get performance statistics"""
    return detector.get_performance_stats()


@app.post("/stats/reset")
async def reset_stats():
    """Reset performance statistics"""
    detector.reset_stats()
    return {"message": "Statistics reset successfully"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "visionguard.api.main:app",
        host=config.get("api_host", "0.0.0.0"),
        port=config.get("api_port", 8000),
        workers=config.get("api_workers", 4),
        reload=False
    )
