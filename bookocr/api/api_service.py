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
    result_id: Optional[str] = None


TEMP_DIR = tempfile.mkdtemp()
RESULTS_DIR = os.path.join(TEMP_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Global variable to track the latest result ID
LATEST_RESULT_ID = None


@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "BookOCR API Service",
        "docs": "/docs",
        "endpoints": [
            "/ocr/text (GET and POST)",
            "/ocr/file (GET and POST)",
            "/ocr/base64 (POST)",
            "/ocr/with-tts (GET and POST)",
            "/ocr/visualize (GET and POST)",
            "/ocr/ssml (GET and POST)",
            "/ocr/ssml-raw (GET and POST)",
            "/ocr/results/{result_id} (GET)",
            "/ocr/results/{result_id}/ssml (GET)",
            "/ocr/results/{result_id}/ssml-raw (GET)",
            "/ocr/results/latest (GET)",
            "/ocr/results/latest/ssml (GET)",
            "/ocr/results/latest/ssml-raw (GET)",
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


def save_result_to_json(result: dict) -> str:
    """Save OCR result to a JSON file and return the result ID"""
    global LATEST_RESULT_ID
    result_id = str(uuid.uuid4())
    result_with_id = {**result, "result_id": result_id}

    # Save to JSON file
    result_path = os.path.join(RESULTS_DIR, f"{result_id}.json")
    with open(result_path, 'w') as f:
        json.dump(result_with_id, f)
    
    # Update the latest result ID
    LATEST_RESULT_ID = result_id
    latest_path = os.path.join(RESULTS_DIR, "latest.json")
    with open(latest_path, 'w') as f:
        json.dump(result_with_id, f)

    logger.info(f"Saved OCR result to {result_path} and updated latest result ID to {result_id}")
    return result_id


@app.get("/ocr/results/{result_id}", response_model=OCRResponse)
async def get_ocr_result(result_id: str):
    """Retrieve OCR results by ID"""
    # Special case for "latest" which will redirect to get_latest_ocr_result
    if result_id == "latest":
        return await get_latest_ocr_result()
        
    result_path = os.path.join(RESULTS_DIR, f"{result_id}.json")

    if not os.path.exists(result_path):
        raise HTTPException(
            status_code=404, detail=f"Result with ID {result_id} not found")

    try:
        with open(result_path, 'r') as f:
            result = json.load(f)
        return result
    except Exception as e:
        logger.error(f"Error reading result file: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error retrieving result: {str(e)}")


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

        # Save result to JSON file and get ID
        result_id = save_result_to_json(result)
        result["result_id"] = result_id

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

        # Save result to JSON file and get ID
        result_id = save_result_to_json(result)
        result["result_id"] = result_id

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

        result = {
            "text": tts_text,
            "processing_time": processing_time,
            "book_type": book_type,
            "tts_response": tts_response,
            "regions": [],
            "regions_count": 0
        }

        # Save result to JSON file and get ID
        result_id = save_result_to_json(result)
        result["result_id"] = result_id

        return result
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

        result = {
            "text": tts_text,
            "processing_time": processing_time,
            "book_type": book_type,
            "regions": [],
            "regions_count": 0
        }

        # Save result to JSON file and get ID
        result_id = save_result_to_json(result)
        result["result_id"] = result_id

        return result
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


@app.get("/ocr/file", response_model=OCRResponse)
async def ocr_file_get(
    book_type: str = "general",
    preprocess: bool = True,
    min_confidence: float = 0.5,
    tts_endpoint: Optional[str] = None,
    file_path: str = None
):
    logger.info(f"Received GET file request with path: {file_path}")
    logger.info(
        f"Parameters: book_type={book_type}, preprocess={preprocess}, min_confidence={min_confidence}")

    if not file_path:
        raise HTTPException(
            status_code=400, detail="file_path parameter is required")

    try:
        if not os.path.exists(file_path):
            raise HTTPException(
                status_code=404, detail=f"File not found: {file_path}")

        # Read image file
        image = cv2.imread(file_path)
        if image is None:
            raise HTTPException(
                status_code=400, detail="Unable to read image file")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        logger.info(f"Image dimensions: {image.shape}")

        # Process with BookOCR
        logger.info("Starting OCR processing...")
        result = process_image(image, book_type, preprocess, min_confidence)
        logger.info(f"OCR completed in {result['processing_time']} seconds")
        logger.info(f"Extracted {len(result['text'])} characters")
        logger.info(f"Found {result['regions_count']} text regions")

        # Save result to JSON file and get ID
        result_id = save_result_to_json(result)
        result["result_id"] = result_id

        # Forward to TTS if endpoint provided
        if tts_endpoint:
            logger.info(f"Forwarding to TTS endpoint: {tts_endpoint}")
            tts_response = await forward_to_tts(result["text"], tts_endpoint)
            result["tts_response"] = tts_response
            logger.info("TTS forwarding completed")

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@app.get("/ocr/text")
async def ocr_text_only_get(
    file_path: str,
    book_type: str = "novel",
    preprocess: bool = True,
    min_confidence: float = 0.5
):
    logger.info(f"Received GET text request with path: {file_path}")

    if not file_path:
        raise HTTPException(
            status_code=400, detail="file_path parameter is required")

    try:
        if not os.path.exists(file_path):
            raise HTTPException(
                status_code=404, detail=f"File not found: {file_path}")

        # Read image file
        image = cv2.imread(file_path)
        if image is None:
            raise HTTPException(
                status_code=400, detail="Unable to read image file")

        # Get text formatted for TTS
        start_time = time.time()
        tts_text = extractor.get_text_for_tts(
            image,
            book_type=book_type,
            preprocess=preprocess,
            min_confidence=min_confidence
        )
        processing_time = time.time() - start_time

        result = {
            "text": tts_text,
            "processing_time": processing_time,
            "book_type": book_type,
            "regions": [],
            "regions_count": 0
        }
        
        # Save result to JSON file and get ID
        result_id = save_result_to_json(result)
        result["result_id"] = result_id

        return result
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@app.get("/ocr/with-tts")
async def ocr_with_tts_get(
    file_path: str,
    tts_endpoint: str,
    book_type: str = "novel",
    preprocess: bool = True,
    min_confidence: float = 0.5
):
    """Extract text from image and forward to TTS endpoint (GET method)"""
    logger.info(f"Received GET with-tts request with path: {file_path}")

    if not file_path:
        raise HTTPException(
            status_code=400, detail="file_path parameter is required")

    try:
        if not os.path.exists(file_path):
            raise HTTPException(
                status_code=404, detail=f"File not found: {file_path}")

        # Read image file
        image = cv2.imread(file_path)
        if image is None:
            raise HTTPException(
                status_code=400, detail="Unable to read image file")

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

        result = {
            "text": tts_text,
            "processing_time": processing_time,
            "book_type": book_type,
            "tts_response": tts_response,
            "regions": [],
            "regions_count": 0
        }
        
        # Save result to JSON file and get ID
        result_id = save_result_to_json(result)
        result["result_id"] = result_id

        return result
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@app.get("/ocr/visualize")
async def visualize_ocr_get(
    file_path: str,
    book_type: str = "general",
    preprocess: bool = True,
    min_confidence: float = 0.5,
    show_confidence: bool = True
):
    logger.info(f"Received GET visualize request with path: {file_path}")

    if not file_path:
        raise HTTPException(
            status_code=400, detail="file_path parameter is required")

    try:
        if not os.path.exists(file_path):
            raise HTTPException(
                status_code=404, detail=f"File not found: {file_path}")

        # Read image file
        image = cv2.imread(file_path)
        if image is None:
            raise HTTPException(
                status_code=400, detail="Unable to read image file")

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
        

@app.get("/ocr/results/latest", response_model=OCRResponse)
async def get_latest_ocr_result():
    """Retrieve the latest OCR results"""
    global LATEST_RESULT_ID
    
    if not LATEST_RESULT_ID:
        # Check if there's a latest.json file
        latest_path = os.path.join(RESULTS_DIR, "latest.json")
        if not os.path.exists(latest_path):
            raise HTTPException(
                status_code=404, detail="No OCR results available yet")
        
        try:
            with open(latest_path, 'r') as f:
                result = json.load(f)
                LATEST_RESULT_ID = result.get("result_id")
                return result
        except Exception as e:
            logger.error(f"Error reading latest result file: {str(e)}")
            raise HTTPException(
                status_code=500, detail=f"Error retrieving latest result: {str(e)}")
    
    # Use the latest result ID to get the result
    result_path = os.path.join(RESULTS_DIR, f"{LATEST_RESULT_ID}.json")
    
    try:
        with open(result_path, 'r') as f:
            result = json.load(f)
        return result
    except Exception as e:
        logger.error(f"Error reading result file: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error retrieving result: {str(e)}")


# Add endpoints to get the latest result in SSML format
@app.get("/ocr/results/latest/ssml")
async def get_latest_ssml():
    """Retrieve the latest OCR results in SSML format"""
    global LATEST_RESULT_ID
    
    if not LATEST_RESULT_ID:
        # Check if there's a latest.json file
        latest_path = os.path.join(RESULTS_DIR, "latest.json")
        if not os.path.exists(latest_path):
            raise HTTPException(
                status_code=404, detail="No OCR results available yet")
        
        try:
            with open(latest_path, 'r') as f:
                result = json.load(f)
                LATEST_RESULT_ID = result.get("result_id")
        except Exception as e:
            logger.error(f"Error reading latest result file: {str(e)}")
            raise HTTPException(
                status_code=500, detail=f"Error retrieving latest result: {str(e)}")
    
    # Redirect to the ocr_ssml_endpoint router's get_ssml_result function
    from bookocr.api.ocr_ssml_endpoint import get_ssml_result
    return await get_ssml_result(LATEST_RESULT_ID)


@app.get("/ocr/results/latest/ssml-raw")
async def get_latest_ssml_raw():
    """Retrieve the latest OCR results in raw SSML format"""
    global LATEST_RESULT_ID
    
    if not LATEST_RESULT_ID:
        # Check if there's a latest.json file
        latest_path = os.path.join(RESULTS_DIR, "latest.json")
        if not os.path.exists(latest_path):
            raise HTTPException(
                status_code=404, detail="No OCR results available yet")
        
        try:
            with open(latest_path, 'r') as f:
                result = json.load(f)
                LATEST_RESULT_ID = result.get("result_id")
        except Exception as e:
            logger.error(f"Error reading latest result file: {str(e)}")
            raise HTTPException(
                status_code=500, detail=f"Error retrieving latest result: {str(e)}")
    
    # Redirect to the ocr_ssml_endpoint router's get_ssml_raw_result function
    from bookocr.api.ocr_ssml_endpoint import get_ssml_raw_result
    return await get_ssml_raw_result(LATEST_RESULT_ID)


# Initialize the LATEST_RESULT_ID on startup
@app.on_event("startup")
async def initialize_latest_result_id():
    """Initialize the latest result ID from the existing latest.json file if it exists"""
    global LATEST_RESULT_ID
    
    latest_path = os.path.join(RESULTS_DIR, "latest.json")
    if os.path.exists(latest_path):
        try:
            with open(latest_path, 'r') as f:
                result = json.load(f)
                LATEST_RESULT_ID = result.get("result_id")
                logger.info(f"Initialized latest result ID to {LATEST_RESULT_ID}")
        except Exception as e:
            logger.error(f"Error reading latest result file on startup: {str(e)}")
            LATEST_RESULT_ID = None
    else:
        LATEST_RESULT_ID = None
        logger.info("No latest result found on startup")


# Add SSML endpoints for accessing by ID
@app.get("/ocr/results/{result_id}/ssml")
async def get_ssml_by_id(result_id: str):
    """Get SSML format for a specific result ID"""
    # Special case for "latest" ID
    if result_id == "latest":
        return await get_latest_ssml()
        
    # Redirect to the SSML endpoint
    from bookocr.api.ocr_ssml_endpoint import get_ssml_result
    return await get_ssml_result(result_id)


@app.get("/ocr/results/{result_id}/ssml-raw")
async def get_ssml_raw_by_id(result_id: str):
    """Get raw SSML format for a specific result ID"""
    # Special case for "latest" ID
    if result_id == "latest":
        return await get_latest_ssml_raw()
        
    # Redirect to the SSML raw endpoint
    from bookocr.api.ocr_ssml_endpoint import get_ssml_raw_result
    return await get_ssml_raw_result(result_id)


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