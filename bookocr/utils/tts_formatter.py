import re
import json
import logging
from typing import Dict, List, Any, Union, Optional

logger = logging.getLogger("tts_formatter")


def format_ocr_for_tts(ocr_result: Dict[str, Any], format_type: str = "json", segment_sentences: bool = True, voice_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Format OCR results for text-to-speech processing.    
    Args:
        ocr_result: The standard OCR result dictionary
        format_type: Output format - either "json" or "ssml"
        segment_sentences: Whether to split text into sentences
        voice_name: Name of TTS voice (for SSML metadata)

    Returns:
        A dictionary containing TTS-ready text output
    """
    text = ocr_result.get("text", "")
    regions = ocr_result.get("regions", [])
    processing_time = ocr_result.get("processing_time", 0)
    if regions:
        logger.info(f"Received {len(regions)} regions, but EMERGENCY mode is bypassing them")
        for i, region in enumerate(regions):
            region_text = region.get("text", "")
            logger.info(f"Region {i} text: {region_text[:30]}... (type={type(region_text)})")
    
    logger.info(f"Using main OCR text for SSML: {text}...") 
    segments = []
    
    if text and isinstance(text, str):
        # Clean and process the main OCR text
        cleaned_text = clean_text_for_tts(text)
        if segment_sentences:
            sentences = split_into_sentences(cleaned_text)
            for sentence in sentences:
                if isinstance(sentence, str) and sentence.strip():
                    segments.append(
                        {
                            "text": sentence.strip(),
                            "confidence": 0.7,  
                            "duration_estimate": estimate_speech_duration(sentence),
                            "word_count": len(sentence.split()),
                        }
                    )
        else:
            segments.append(
                {
                    "text": cleaned_text,
                    "confidence": 0.9, 
                    "duration_estimate": estimate_speech_duration(cleaned_text),
                    "word_count": len(cleaned_text.split()),
                }
            )
    else:
        logger.error(f"No valid text for TTS formatting. OCR result: {ocr_result}")
        return {
            "metadata": {
                "processing_time": processing_time,
                "voice_name": voice_name or "default",
                "format": format_type.lower()
            },
            "ssml": "<speak>ERROR: No valid text content for TTS.</speak>",
            "raw_text": "",
        }

    if format_type.lower() == "ssml":
        return create_ssml_output(segments, processing_time, voice_name)
    else:
        return create_json_output(segments, processing_time)


def create_json_output(
    segments: List[Dict[str, Any]], processing_time: float
) -> Dict[str, Any]:
    """Create a JSON-structured output for TTS systems"""
    return {
        "metadata": {
            "processing_time": processing_time,
            "segments_count": len(segments),
            "total_words": sum(seg.get("word_count", 0) for seg in segments),
        },
        "segments": segments,
    }


def create_ssml_output(
    segments: List[Dict[str, Any]],
    processing_time: float,
    voice_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Create an output with SSML markup for advanced TTS systems"""
    ssml = "<speak>\n"
    raw_text = []
    
    for segment in segments:
        text = segment.get("text", "")
        confidence = segment.get("confidence", 0)
        
        if not text:
            continue
            
        raw_text.append(text)
        if confidence < 0.8:
            ssml += f'<prosody rate="slow">{text}</prosody>'
        else:
            ssml += text
            
        ssml += '<break time="500ms"/>\n'
        
    ssml += "</speak>"
    
    return {
        "metadata": {
            "processing_time": processing_time,
            "voice_name": voice_name or "default",
            "format": "ssml",
            "orientation_corrected": True  # Assuming the OCR text is from corrected orientation
        },
        "ssml": ssml,
        "raw_text": " ".join(raw_text),
    }


def clean_text_for_tts(text: str) -> str:
    """Clean OCR text to improve TTS quality"""
    text = re.sub(r"\s+", " ", text)
    # Fix common OCR errors
    text = text.replace("l<", "k")  
    text = text.replace("rn", "m") 
    text = re.sub(r"([.,!?;:])(\w)", r"\1 \2", text)
    text = "".join(c for c in text if c.isprintable())
    text = text.replace('"', '"').replace('"', '"')

    return text.strip()


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using simple rules"""
    sentence_endings = r"(?<=[.!?])\s+"
    sentences = re.split(sentence_endings, text)
    return [s for s in sentences if s.strip()]


def estimate_speech_duration(text: str) -> float:
    """Estimate speech duration in seconds based on word count"""
    word_count = len(text.split())
    duration_seconds = (word_count / 150) * 60
    return round(duration_seconds + 0.5, 2)
