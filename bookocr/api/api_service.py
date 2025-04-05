from core.book_text_extraction import BookTextExtractor
import os
import uuid
import tempfile
import base64
from typing import List, Dict, Optional, Union
import io
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn
import time

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


app = FastAPI(
    title="BookOCR API",
    description="API for extracting text from book images",
    version="0.1.0"
)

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
            "/ocr/base64"
        ]
    }


@app.post("/ocr/file", response_model=OCRResponse)
async def ocr_file(
    file: UploadFile = File(...),
    book_type: str = Form("general"),
    preprocess: bool = Form(True),
    min_confidence: float = Form(0.5)
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()

    try:
        # Convert to numpy array
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process with BookOCR
        return process_image(image, book_type, preprocess, min_confidence)
    except Exception as e:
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
        return process_image(
            image,
            request.book_type,
            request.preprocess,
            request.min_confidence
        )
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
        result = extractor.extract_text(
            image,
            book_type=book_type,
            preprocess=preprocess,
            return_details=True
        )

        tts_text = extractor.get_text_for_tts(
            image,
            book_type=book_type,
            preprocess=False, 
            min_confidence=min_confidence
        )

        regions = []
        for bbox, text, confidence in result['results']:
            if confidence >= min_confidence:
                bbox_list = [[int(p[0]), int(p[1])] for p in bbox]
                regions.append({
                    "text": text,
                    "confidence": float(confidence),
                    "bbox": bbox_list
                })

        return {
            "text": tts_text,
            "processing_time": result['processing_time'],
            "regions": regions,
            "book_type": book_type,
            "regions_count": len(regions)
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@app.on_event("shutdown")
def cleanup():
    """Remove temporary files on shutdown"""
    import shutil
    shutil.rmtree(TEMP_DIR, ignore_errors=True)


# Run the API server
if __name__ == "__main__":
    print("Loading OCR model...")
    extractor.load_model()
    print("Model loaded, starting server...")

    # Run server
    uvicorn.run(
        "api_service:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )
