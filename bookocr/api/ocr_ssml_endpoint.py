import os
import logging
import time
import sys
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks, Response
from pydantic import BaseModel
from typing import Dict, Optional, Any, List, Union
import numpy as np
import cv2
import requests
import json
import uuid
import tempfile
from pathlib import Path

# Import the tts_formatter utility
from bookocr.utils.tts_formatter import format_ocr_for_tts

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ocr_ssml_endpoint")

# Create router
router = APIRouter(
    tags=["OCR"],
    responses={404: {"description": "Not found"}}
)


class OCRSSMLResponse(BaseModel):
    text: str
    processing_time: float
    ssml: str
    regions_count: int
    book_type: str
    tts_forwarded: bool
    tts_response: Optional[Dict[str, Any]] = None
    result_id: Optional[str] = None


def get_extractor():
    from bookocr.api import api_service
    return api_service.extractor


def get_results_dir():
    """Get or create the results directory"""
    try:
        # Try to import from parent module
        from bookocr.api import api_service
        return api_service.RESULTS_DIR
    except ImportError:
        # Create a new directory if not available
        results_dir = os.path.join(tempfile.gettempdir(), "bookocr_results")
        os.makedirs(results_dir, exist_ok=True)
        return results_dir


def save_ssml_result_to_json(result: dict) -> str:
    """Save SSML result to a JSON file and return the result ID"""
    result_id = str(uuid.uuid4())
    result_with_id = {**result, "result_id": result_id}

    # Save to JSON file
    results_dir = get_results_dir()
    result_path = os.path.join(results_dir, f"{result_id}.json")
    with open(result_path, 'w') as f:
        json.dump(result_with_id, f)
    
    # Update the latest result ID in the parent module
    try:
        # Try to update the global variable in the parent module
        from bookocr.api import api_service
        
        # Update the global variable if it exists
        if hasattr(api_service, 'LATEST_RESULT_ID'):
            sys.modules['bookocr.api.api_service'].LATEST_RESULT_ID = result_id
            
            # Also update the latest.json file
            latest_path = os.path.join(results_dir, "latest.json")
            with open(latest_path, 'w') as f:
                json.dump(result_with_id, f)
                
            logger.info(f"Updated global LATEST_RESULT_ID to {result_id}")
    except (ImportError, AttributeError) as e:
        logger.warning(f"Could not update global LATEST_RESULT_ID: {str(e)}")

    logger.info(f"Saved SSML result to {result_path}")
    return result_id


def convert_to_ssml(text: str, add_breaks: bool = True, voice_name: str = "en-US-Standard-B") -> str:
    """Convert plain text to SSML format with appropriate tags"""
    # Replace special characters
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")

    # Format paragraph breaks if requested
    if add_breaks:
        # Add paragraph breaks
        text = text.replace("\n\n", '</p><p>')
        text = f"<p>{text}</p>"

    # Basic SSML formatting
    ssml = f"""<?xml version="1.0"?>
    <speak version="1.1" 
        xmlns="http://www.w3.org/2001/10/synthesis"
        xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
        xsi:schemaLocation="http://www.w3.org/2001/10/synthesis
                    http://www.w3.org/TR/speech-synthesis/synthesis.xsd"
        xml:lang="en-US">
        
        <voice name="{voice_name}">
            <prosody rate="medium" pitch="medium">
                {text}
            </prosody>
        </voice>
    </speak>"""

    return ssml


@router.get("/ocr/ssml", response_model=OCRSSMLResponse)
async def ocr_ssml_get(
    background_tasks: BackgroundTasks,
    file_path: str,
    book_type: str = "general",
    preprocess: bool = True,
    min_confidence: float = 0.6,
    segment_sentences: bool = True,
    voice_name: str = "en-US-Standard-B",
    tts_endpoint: Optional[str] = None,
    format_type: str = "ssml"
):
    """
    Process an image with OCR and convert text to SSML format using GET method with file path.

    Parameters:
    - **file_path**: Path to the image file to extract text from
    - **book_type**: Type of book for OCR optimization (novel, textbook, etc.)
    - **preprocess**: Whether to preprocess the image
    - **min_confidence**: Minimum confidence threshold for OCR results
    - **segment_sentences**: Whether to segment text into sentences
    - **voice_name**: Voice to use for TTS
    - **tts_endpoint**: Optional endpoint to forward SSML to for TTS
    - **format_type**: Format type (ssml or plain)
    """
    logger.info(f"Processing OCR-SSML GET request for file: {file_path}")

    # Validate file path
    if not file_path:
        raise HTTPException(
            status_code=400, detail="file_path parameter is required")

    if not os.path.exists(file_path):
        raise HTTPException(
            status_code=404, detail=f"File not found: {file_path}")

    start_time = time.time()

    try:
        # Read image file
        image = cv2.imread(file_path)
        if image is None:
            raise HTTPException(
                status_code=400, detail="Unable to read image file")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        from bookocr.api.api_service import process_image

        ocr_result = process_image(
            image, book_type=book_type, preprocess=preprocess, min_confidence=min_confidence)
        ssml_output = format_ocr_for_tts(
            ocr_result,
            format_type="ssml",
            segment_sentences=segment_sentences,
            voice_name=voice_name
        )

        # Prepare response
        response = {
            "text": ocr_result.get("text", ""),
            "processing_time": time.time() - start_time,
            "ssml": ssml_output["ssml"],
            "regions_count": ocr_result.get("regions_count", 0),
            "book_type": book_type,
            "tts_forwarded": False
        }

        # Forward to TTS if endpoint provided
        if tts_endpoint:
            response["tts_forwarded"] = True

            # Use background task to forward to TTS service
            background_tasks.add_task(
                forward_ocr_to_tts,
                tts_endpoint,
                ssml_output,
                voice_name,
                response
            )

        return response

    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@router.post("/ocr/ssml", response_model=OCRSSMLResponse)
async def ocr_ssml(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    book_type: str = Form("general"),
    preprocess: bool = Form(True),
    min_confidence: float = Form(0.6),
    segment_sentences: bool = Form(True),
    voice_name: str = Form("en-US-Standard-B"),
    tts_endpoint: Optional[str] = Form("http://proxy-server-version2-792917752.eu-north-1.elb.amazonaws.com/upload"),
    format_type: str = Form("ssml")
):
    """
    Process an image with OCR and convert text to SSML format.

    This endpoint fits with the existing BookOCR API structure but adds SSML output
    specifically designed for TTS services.

    Parameters:
    - **file**: Image file to extract text from
    - **book_type**: Type of book for OCR optimization (novel, textbook, etc.)
    - **preprocess**: Whether to preprocess the image
    - **min_confidence**: Minimum confidence threshold for OCR results
    - **segment_sentences**: Whether to segment text into sentences
    - **voice_name**: Voice to use for TTS
    - **tts_endpoint**: Optional endpoint to forward SSML to for TTS
    - **format_type**: Format type (ssml or plain)
    """
    logger.info(f"Processing OCR-SSML request for file: {file.filename}")

    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    start_time = time.time()

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        from bookocr.api.api_service import process_image

        ocr_result = process_image(
            image, book_type=book_type, preprocess=preprocess, min_confidence=min_confidence)
        ssml_output = format_ocr_for_tts(
            ocr_result,
            format_type="ssml",
            segment_sentences=segment_sentences,
            voice_name=voice_name
        )

        # Prepare response
        response = {
            "text": ocr_result.get("text", ""),
            "processing_time": time.time() - start_time,
            "ssml": ssml_output["ssml"],
            "regions_count": ocr_result.get("regions_count", 0),
            "book_type": book_type,
            "tts_forwarded": False
        }

        # Save result to JSON file and get ID
        result_id = save_ssml_result_to_json(response)
        response["result_id"] = result_id

        # Forward to TTS if endpoint provided
        if tts_endpoint:
            response["tts_forwarded"] = True

            # Use background task to forward to TTS service
            background_tasks.add_task(
                forward_ocr_to_tts,
                tts_endpoint,
                ssml_output,
                voice_name,
                response
            )

        return response

    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error processing image: {str(e)}")


@router.get("/ocr/ssml-raw")
async def ocr_to_ssml_raw_get(
    file_path: str,
    book_type: str = "general",
    preprocess: bool = True,
    min_confidence: float = 0.6,
    add_breaks: bool = True,
    voice_name: str = "en-US-Standard-B"
):
    """
    Extract text from image and return in SSML format as XML using GET method with file path.

    Parameters:
    - **file_path**: Path to the image file to extract text from
    - **book_type**: Type of book for OCR optimization (novel, textbook, etc.)
    - **preprocess**: Whether to preprocess the image
    - **min_confidence**: Minimum confidence threshold for OCR results
    - **add_breaks**: Add paragraph breaks in SSML output
    - **voice_name**: Voice to use for TTS
    """
    logger.info(f"Received SSML-Raw GET request for file: {file_path}")

    # Validate file path
    if not file_path:
        raise HTTPException(
            status_code=400, detail="file_path parameter is required")

    if not os.path.exists(file_path):
        raise HTTPException(
            status_code=404, detail=f"File not found: {file_path}")

    try:
        # Read image file
        image = cv2.imread(file_path)
        if image is None:
            raise HTTPException(
                status_code=400, detail="Unable to read image file")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        start_time = time.time()

        # Process with BookOCR
        from bookocr.api.api_service import process_image

        ocr_result = process_image( image, book_type=book_type, preprocess=preprocess, min_confidence=min_confidence)

        # Get the extracted text
        text = ocr_result.get("text", "")

        # Convert to SSML
        ssml = convert_to_ssml(
            text, add_breaks=add_breaks, voice_name=voice_name)

        processing_time = time.time() - start_time
        logger.info(
            f"OCR and SSML conversion completed in {processing_time:.2f} seconds")

        # Return SSML as XML
        return Response(content=ssml, media_type="application/ssml+xml", headers={"X-Processing-Time": str(processing_time)})

    except Exception as e:
        logger.error(f"Error in SSML conversion: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Error processing image or generating SSML: {str(e)}")


@router.post("/ocr/ssml-raw")
async def ocr_to_ssml_raw(
    file: UploadFile = File(...),
    book_type: str = Form("general"),
    preprocess: bool = Form(True),
    min_confidence: float = Form(0.6),
    add_breaks: bool = Form(True),
    voice_name: str = Form("en-US-Standard-B")
):
    """
    Extract text from image and return in SSML format as XML

    Parameters:
    - **file**: Image file to extract text from
    - **book_type**: Type of book for OCR optimization (novel, textbook, etc.)
    - **preprocess**: Whether to preprocess the image
    - **min_confidence**: Minimum confidence threshold for OCR results
    - **add_breaks**: Add paragraph breaks in SSML output
    - **voice_name**: Voice to use for TTS
    """
    logger.info(f"Received SSML-Raw request: {file.filename}")

    # Validate file type
    if not file.content_type.startswith("image/"):
        logger.error(f"Invalid file type: {file.content_type}")
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        # Read the image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        start_time = time.time()

        # Process with BookOCR
        from bookocr.api.api_service import process_image

        ocr_result = process_image(
            image, book_type=book_type, preprocess=preprocess, min_confidence=min_confidence)

        # Get the extracted text
        text = ocr_result.get("text", "")

        # Convert to SSML
        ssml = convert_to_ssml(
            text, add_breaks=add_breaks, voice_name=voice_name)

        processing_time = time.time() - start_time
        logger.info(
            f"OCR and SSML conversion completed in {processing_time:.2f} seconds")

        # Return SSML as XML
        return Response(content=ssml, media_type="application/ssml+xml", headers={"X-Processing-Time": str(processing_time)})

    except Exception as e:
        logger.error(f"Error in SSML conversion: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Error processing image or generating SSML: {str(e)}")


async def forward_ocr_to_tts(tts_endpoint, ssml_output, voice_name, response_dict):
    """Forward SSML to TTS service."""
    try:
        payload = {
            "ssml": ssml_output["ssml"],
            "voice": voice_name,
            "output_format": "mp3"
        }

        # Send to TTS service
        logger.info(f"Forwarding SSML to TTS service: {tts_endpoint}")
        response = requests.post(
            tts_endpoint,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30
        )

        # Process response
        if response.status_code == 200:
            logger.info("Successfully received response from TTS service")
            response_dict["tts_response"] = response.json()

            # Save audio if available
            if "audio_content" in response.json():
                try:
                    os.makedirs("output", exist_ok=True)
                    import base64
                    audio_data = base64.b64decode(
                        response.json()["audio_content"])
                    timestamp = int(time.time())
                    with open(f"output/speech_{timestamp}.mp3", "wb") as f:
                        f.write(audio_data)
                    logger.info(
                        f"Saved audio to output/speech_{timestamp}.mp3")
                except Exception as e:
                    logger.error(f"Error saving audio: {str(e)}")
        else:
            logger.error(
                f"Error from TTS service: {response.status_code} - {response.text}")
            response_dict["tts_response"] = {
                "error": f"TTS service error: {response.status_code}"}

    except Exception as e:
        logger.error(f"Error forwarding to TTS service: {str(e)}")
        response_dict["tts_response"] = {"error": str(e)}


@router.get("/ocr/results/{result_id}/ssml")
async def get_ssml_result(result_id: str):
    """Retrieve SSML results by ID"""
    # Special case for "latest"
    if result_id.lower() == "latest":
        try:
            # Try to get the latest result ID from the parent module
            try:
                from bookocr.api import api_service
                if hasattr(api_service, 'LATEST_RESULT_ID') and api_service.LATEST_RESULT_ID:
                    result_id = api_service.LATEST_RESULT_ID
                else:
                    raise HTTPException(status_code=404, detail="No latest result available")
            except ImportError:
                # Try to read from latest.json
                results_dir = get_results_dir()
                latest_path = os.path.join(results_dir, "latest.json")
                if os.path.exists(latest_path):
                    with open(latest_path, 'r') as f:
                        latest_result = json.load(f)
                        result_id = latest_result.get("result_id")
                        if not result_id:
                            raise HTTPException(status_code=404, detail="Invalid latest result data")
                else:
                    raise HTTPException(status_code=404, detail="No latest result available")
        except Exception as e:
            logger.error(f"Error retrieving latest result: {str(e)}")
            raise HTTPException(status_code=404, detail="No latest result available")

    results_dir = get_results_dir()
    result_path = os.path.join(results_dir, f"{result_id}.json")

    if not os.path.exists(result_path):
        raise HTTPException(
            status_code=404, detail=f"Result with ID {result_id} not found")

    try:
        with open(result_path, 'r') as f:
            result = json.load(f)

        # Check if this is an SSML result
        if "ssml" not in result:
            raise HTTPException(
                status_code=400, detail="The requested result does not contain SSML data")

        return result
    except Exception as e:
        logger.error(f"Error reading result file: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error retrieving result: {str(e)}")


@router.get("/ocr/results/{result_id}/ssml-raw")
async def get_ssml_raw_result(result_id: str):
    """Retrieve raw SSML XML by ID"""
    # Special case for "latest"
    if result_id.lower() == "latest":
        try:
            # Try to get the latest result ID from the parent module
            try:
                from bookocr.api import api_service
                if hasattr(api_service, 'LATEST_RESULT_ID') and api_service.LATEST_RESULT_ID:
                    result_id = api_service.LATEST_RESULT_ID
                else:
                    raise HTTPException(status_code=404, detail="No latest result available")
            except ImportError:
                # Try to read from latest.json
                results_dir = get_results_dir()
                latest_path = os.path.join(results_dir, "latest.json")
                if os.path.exists(latest_path):
                    with open(latest_path, 'r') as f:
                        latest_result = json.load(f)
                        result_id = latest_result.get("result_id")
                        if not result_id:
                            raise HTTPException(status_code=404, detail="Invalid latest result data")
                else:
                    raise HTTPException(status_code=404, detail="No latest result available")
        except Exception as e:
            logger.error(f"Error retrieving latest result: {str(e)}")
            raise HTTPException(status_code=404, detail="No latest result available")

    results_dir = get_results_dir()
    result_path = os.path.join(results_dir, f"{result_id}.json")

    if not os.path.exists(result_path):
        raise HTTPException(
            status_code=404, detail=f"Result with ID {result_id} not found")

    try:
        with open(result_path, 'r') as f:
            result = json.load(f)

        # Check if this is an SSML result
        if "ssml" not in result:
            raise HTTPException(
                status_code=400, detail="The requested result does not contain SSML data")

        # Return the raw SSML
        return Response(
            content=result["ssml"],
            media_type="application/ssml+xml",
            headers={
                "X-Processing-Time": str(result.get("processing_time", 0))}
        )
    except Exception as e:
        logger.error(f"Error reading result file: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error retrieving result: {str(e)}")
