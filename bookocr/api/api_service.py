from bookocr.core.book_text_extraction import BookTextExtractor
import os
import uuid
import tempfile
import base64
import json
import requests
from typing import List, Dict, Optional, Union
import io
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, HttpUrl
import uvicorn
import time
import logging

from bookocr.api.ocr_ssml_endpoint import router as ocr_ssml_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("bookocr_api")

app = FastAPI(
    title="BookOCR API",
    description="API for extracting text from book images and forwarding to TTS",
    version="0.1.0"
)

app.include_router(ocr_ssml_router)

extractor = BookTextExtractor(
    languages=['en'],
    gpu=False,
    verbose=False
)


class OCRRequest(BaseModel):
    """Request model for OCR API calls with base64 encoded image"""
    image_base64: str
    book_type: str = "general"
    preprocess: bool = True
    min_confidence: float = 0.5
    tts_endpoint: Optional[HttpUrl] = None


class TTSForwardRequest(BaseModel):
    """Request model for forwarding text to TTS endpoint"""
    text: str
    tts_endpoint: HttpUrl


class TextRegion(BaseModel):
    """Model for a detected text region"""
    text: str
    confidence: float
    bbox: List[List[int]]


class OCRResponse(BaseModel):
    """Response model for OCR API calls"""
    text: str
    processing_time: float
    regions: List[TextRegion]
    book_type: str
    regions_count: int
    tts_response: Optional[Dict] = None


TEMP_DIR = tempfile.mkdtemp()


@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "BookOCR API Service",
        "docs": "/docs",
        "endpoints": [
            "/ocr/text",
            "/ocr/file",
            "/ocr/base64",
            "/ocr/with-tts",
            "/ocr/ssml"  
        ]
    }


async def forward_to_tts(text: str, tts_endpoint: str) -> Dict:
    """Forward extracted text to a TTS endpoint"""
    try:
        payload = {"text": text}
        response = requests.post(tts_endpoint, json=payload)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": f"Failed to forward to TTS: {str(e)}"}


@app.post("/ocr/file", response_model=OCRResponse)
async def ocr_file(
    file: UploadFile = File(...),
    book_type: str = Form("general"),
    preprocess: bool = Form(True),
    min_confidence: float = Form(0.5),
    tts_endpoint: Optional[str] = Form(None)
):
    logger.info(f"Received file upload request: {file.filename}")
    logger.info(
        f"Parameters: book_type={book_type}, preprocess={preprocess}, min_confidence={min_confidence}")

    if not file.content_type.startswith("image/"):
        logger.error(f"Invalid file type: {file.content_type}")
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    logger.info(f"Read {len(contents)} bytes from uploaded file")

    try:
        # Convert to numpy array
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        logger.info(f"Image dimensions: {image.shape}")

        # Process with BookOCR
        logger.info("Starting OCR processing...")
        result = process_image(image, book_type, preprocess, min_confidence)
        logger.info(f"OCR completed in {result['processing_time']} seconds")
        logger.info(f"Extracted {len(result['text'])} characters")
        logger.info(f"Found {result['regions_count']} text regions")

        # Forward to TTS if endpoint provided
        if tts_endpoint:
            logger.info(f"Forwarding to TTS endpoint: {tts_endpoint}")
            tts_response = await forward_to_tts(result["text"], tts_endpoint)
            result["tts_response"] = tts_response
            logger.info("TTS forwarding completed")

        return result
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/ocr/base64", response_model=OCRResponse)
async def ocr_base64(request: OCRRequest):
    try:
        # Decode base64 image
        image_data = base64.b64decode(request.image_base64)
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process with BookOCR
        result = process_image(
            image,
            request.book_type,
            request.preprocess,
            request.min_confidence
        )

        # Forward to TTS if endpoint provided
        if request.tts_endpoint:
            tts_response = await forward_to_tts(result["text"], str(request.tts_endpoint))
            result["tts_response"] = tts_response

        return result
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/ocr/with-tts")
async def ocr_with_tts(
    file: UploadFile = File(...),
    tts_endpoint: str = Form(...),
    book_type: str = Form("novel"),
    preprocess: bool = Form(True),
    min_confidence: float = Form(0.5),
    background_tasks: BackgroundTasks = None
):
    """Extract text from image and forward to TTS endpoint"""
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Read the image
    contents = await file.read()

    try:
        # Convert to numpy array
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Get text formatted for TTS
        start_time = time.time()
        tts_text = extractor.get_text_for_tts(
            image,
            book_type=book_type,
            preprocess=preprocess,
            min_confidence=min_confidence
        )
        processing_time = time.time() - start_time

        # Forward to TTS endpoint
        tts_response = await forward_to_tts(tts_text, tts_endpoint)

        return {
            "text": tts_text,
            "processing_time": processing_time,
            "book_type": book_type,
            "tts_response": tts_response
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/ocr/text")
async def ocr_text_only(
    file: UploadFile = File(...),
    book_type: str = Form("novel"),
    preprocess: bool = Form(True),
    min_confidence: float = Form(0.5)
):
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Read the image
    contents = await file.read()

    try:
        # Convert to numpy array
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Get text formatted for TTS
        start_time = time.time()
        tts_text = extractor.get_text_for_tts(
            image,
            book_type=book_type,
            preprocess=preprocess,
            min_confidence=min_confidence
        )
        processing_time = time.time() - start_time

        return {
            "text": tts_text,
            "processing_time": processing_time,
            "book_type": book_type
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/ocr/visualize")
async def visualize_ocr(
    file: UploadFile = File(...),
    book_type: str = Form("general"),
    preprocess: bool = Form(True),
    min_confidence: float = Form(0.5),
    show_confidence: bool = Form(True)
):
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Read the image
    contents = await file.read()

    try:
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Extract regions
        regions = extractor.get_regions_and_confidences(
            image,
            book_type=book_type,
            preprocess=preprocess,
            min_confidence=min_confidence
        )

        # Create annotated image
        annotated = extractor.create_annotated_image(
            image,
            regions=regions,
            show_confidence=show_confidence
        )

        # Create a temporary file for the annotated image
        output_filename = f"{TEMP_DIR}/{uuid.uuid4()}.jpg"
        annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_filename, annotated_bgr)

        # Return the file
        return FileResponse(
            output_filename,
            media_type="image/jpeg",
            filename="ocr_result.jpg"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


def process_image(image, book_type="general", preprocess=True, min_confidence=0.5):
    """Process an image with BookOCR and return standardized results"""
    try:
        start_time = time.time()
        logger.info(f"Starting image processing with book_type={book_type}")

        result = extractor.extract_text(
            image, book_type=book_type, preprocess=preprocess, return_details=True)

        tts_text = extractor.get_text_for_tts(
            image,
            book_type=book_type,
            preprocess=False,
            min_confidence=min_confidence
        )

        regions = []
        for item in result['results']:
            if len(item) == 3:
                bbox, text, confidence = item
            elif len(item) == 2:
                bbox, text = item
                confidence = 1.0
            else:
                continue

            if confidence >= min_confidence:
                bbox_list = [[int(p[0]), int(p[1])] for p in bbox]
                regions.append({
                    "text": text,
                    "confidence": float(confidence),
                    "bbox": bbox_list
                })

        processing_time = time.time() - start_time
        logger.info(f"Processed image in {processing_time:.2f} seconds")
        logger.info(
            f"Found {len(regions)} text regions with confidence >= {min_confidence}")

        return {
            "text": tts_text,
            "processing_time": processing_time,
            "regions": regions,
            "book_type": book_type,
            "regions_count": len(regions)
        }
    except Exception as e:
        logger.error(f"Error in process_image: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@app.on_event("shutdown")
def cleanup():
    """Remove temporary files on shutdown"""
    import shutil
    shutil.rmtree(TEMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    print("Loading OCR model...")
    extractor.load_model()
    print("Model loaded, starting server...")

    # Run server
    uvicorn.run(
        "bookocr.api.api_service:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
