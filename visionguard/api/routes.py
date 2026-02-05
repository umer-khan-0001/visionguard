"""
API Routes Module
Additional API endpoints for streaming, webhooks, etc.
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from typing import Optional
import asyncio
import cv2
import json
from loguru import logger

from visionguard.core.detector import IndustrialDetector
from visionguard.utils.config import Config

router = APIRouter()
config = Config()


@router.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    """
    WebSocket endpoint for real-time detection
    
    Client sends frames, receives detection results
    """
    await websocket.accept()
    logger.info("WebSocket connection established")
    
    detector = IndustrialDetector(
        model_name=config.get("model_name", "visionguard-ppe-v8m"),
        confidence=config.get("confidence_threshold", 0.65),
        device=config.get("device", "cuda")
    )
    
    try:
        while True:
            # Receive frame data
            data = await websocket.receive_bytes()
            
            # Decode image
            import numpy as np
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is not None:
                # Run detection
                detections = detector.detect_image(frame)
                violations = detector.check_violations(detections)
                
                # Send results
                result = {
                    "detections": [
                        {
                            "class_name": d.class_name,
                            "confidence": float(d.confidence),
                            "bbox": d.bbox
                        }
                        for d in detections
                    ],
                    "violations": violations
                }
                
                await websocket.send_json(result)
    
    except WebSocketDisconnect:
        logger.info("WebSocket connection closed")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.close()


@router.get("/stream/{stream_id}")
async def stream_detection(stream_id: str, skip_frames: int = 0):
    """
    Stream detection results from video source
    
    Args:
        stream_id: Stream identifier or RTSP URL
        skip_frames: Number of frames to skip
    """
    async def generate():
        detector = IndustrialDetector()
        
        for frame, detections in detector.detect_stream(stream_id, skip_frames=skip_frames):
            # Encode frame with detections
            from visionguard.utils.visualization import draw_detections
            annotated = draw_detections(frame, detections)
            
            _, buffer = cv2.imencode('.jpg', annotated)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@router.post("/webhook/register")
async def register_webhook(url: str, events: list):
    """Register webhook for alerts"""
    # TODO: Implement webhook registration
    return {"message": "Webhook registered", "url": url, "events": events}
