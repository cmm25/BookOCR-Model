import os
import logging
import time
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks, Response
from pydantic import BaseModel
from typing import Dict, Optional, Any, List
import numpy as np
import cv2
import requests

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


def get_extractor():
    from bookocr.api import api_service
    return api_service.extractor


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


@router.post("/ocr/ssml", response_model=OCRSSMLResponse)
async def ocr_ssml(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    book_type: str = Form("general"),
    preprocess: bool = Form(True),
    min_confidence: float = Form(0.6),
    segment_sentences: bool = Form(True),
    voice_name: str = Form("en-US-Standard-B"),
    tts_endpoint: Optional[str] = Form(None),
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

        ocr_result = process_image(image, book_type=book_type, preprocess=preprocess, min_confidence=min_confidence)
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

        ocr_result = process_image( image,book_type=book_type, preprocess=preprocess, min_confidence=min_confidence )

        # Get the extracted text
        text = ocr_result.get("text", "")

        # Convert to SSML
        ssml = convert_to_ssml(
            text, add_breaks=add_breaks, voice_name=voice_name)

        processing_time = time.time() - start_time
        logger.info( f"OCR and SSML conversion completed in {processing_time:.2f} seconds")

        # Return SSML as XML
        return Response(content=ssml,media_type="application/ssml+xml", headers={"X-Processing-Time": str(processing_time)})

    except Exception as e:
        logger.error(f"Error in SSML conversion: {str(e)}", exc_info=True)
        raise HTTPException( status_code=500,detail=f"Error processing image or generating SSML: {str(e)}")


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
