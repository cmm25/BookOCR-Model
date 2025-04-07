# BookOCR API Service

This API service allows external systems (like object detection models) to send images to BookOCR for text extraction. It can also forward the extracted text to a Text-to-Speech (TTS) endpoint.

## Deployment Options

### Local Deployment

#### 1. Install requirements

```bash
pip install fastapi uvicorn python-multipart requests
```

#### 2. Run the API server

```bash
# From the project root directory
uvicorn bookocr.api.api_service:app --host 0.0.0.0 --port 8000
```

This will start the API server on port 8000, accessible from any device on the network.

### Production Deployment

#### Docker Deployment

```bash
# Build the Docker image
docker build -t bookocr-api -f bookocr/api/Dockerfile .

# Run the container
docker run -p 8000:8000 bookocr-api
```

#### Cloud Hosting Options (24/7 Access)

For 24/7 access, several free or affordable cloud hosting options are available:

1. **Render.com** (Recommended)

   - Free tier with 750 hours/month (enough for 24/7)
   - Docker support
   - Deployment steps:
     1. Create a Render account
     2. Create a new Web Service
     3. Connect your GitHub repository
     4. Select Docker as runtime
     5. Set the root directory to where your Dockerfile is located

2. **Google Cloud Run**

   - Free tier includes 2 million requests/month
   - Deployment steps:
     1. Install Google Cloud SDK
     2. Build and push your Docker image:
        ```bash
        gcloud builds submit --tag gcr.io/YOUR-PROJECT-ID/bookocr-api
        gcloud run deploy --image gcr.io/YOUR-PROJECT-ID/bookocr-api
        ```

3. **PythonAnywhere**

   - Free tier with limitations
   - Manual setup process but good for Python applications

4. **Railway.app**
   - Free tier with $5 credit/month
   - Simple GitHub integration

## API Endpoints

### Object Detection to OCR Integration

The main endpoint for integration with object detection systems:

```
POST /ocr/file
```

Parameters:

- `file`: The image file (multipart/form-data)
- `book_type`: Type of book (default: "general")
- `preprocess`: Whether to apply preprocessing (default: true)
- `min_confidence`: Minimum confidence threshold (default: 0.5)
- `tts_endpoint` (optional): URL of a TTS service to forward the extracted text

Response:

```json
{
  "text": "Extracted text formatted for reading...",
  "processing_time": 0.534,
  "regions": [
    {
      "text": "Chapter 1",
      "confidence": 0.98,
      "bbox": [
        [10, 20],
        [100, 20],
        [100, 40],
        [10, 40]
      ]
    }
  ],
  "book_type": "novel",
  "regions_count": 5,
  "tts_response": {
    "audio_url": "https://tts-service.com/audio/12345.mp3",
    "duration": 15.3
  }
}
```

### OCR with TTS Integration

For direct OCR with TTS forwarding:

```
POST /ocr/with-tts
```

Parameters:

- `file`: The image file (multipart/form-data)
- `tts_endpoint`: URL of the TTS service to forward the extracted text (required)
- `book_type`: Type of book (default: "novel")
- `preprocess`: Whether to apply preprocessing (default: true)
- `min_confidence`: Minimum confidence threshold (default: 0.5)

Response:

```json
{
  "text": "Extracted text formatted for reading...",
  "processing_time": 0.534,
  "book_type": "novel",
  "tts_response": {
    "audio_url": "https://tts-service.com/audio/12345.mp3",
    "duration": 15.3
  }
}
```

### Base64 Image with TTS Integration

```
POST /ocr/base64
```

Request body:

```json
{
  "image_base64": "base64_encoded_image_data",
  "book_type": "novel",
  "preprocess": true,
  "min_confidence": 0.5,
  "tts_endpoint": "https://your-tts-service.com/api/synthesize"
}
```

Response is identical to the `/ocr/file` endpoint.

## Usage Examples

### OCR with TTS Forwarding Example

```python
import requests

def send_image_to_ocr_and_tts(image_path, tts_endpoint):
    """Send an image to OCR API and forward to TTS."""
    url = "http://ocr-api-server:8000/ocr/with-tts"

    with open(image_path, "rb") as f:
        files = {"file": f}
        data = {
            "book_type": "novel",
            "preprocess": "true",
            "min_confidence": "0.5",
            "tts_endpoint": tts_endpoint
        }

        response = requests.post(url, files=files, data=data)

        if response.status_code == 200:
            result = response.json()
            print(f"Extracted text: {result['text'][:100]}...")
            print(f"TTS response: {result['tts_response']}")
            return result
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
            return None

# Example usage
tts_result = send_image_to_ocr_and_tts(
    "detected_book.jpg",
    "https://your-tts-service.com/api/synthesize"
)
```

### Object Detection Pipeline with OCR and TTS

```python
import cv2
import requests
import numpy as np

def process_frame_with_ocr_and_tts(frame, tts_endpoint):
    """Process a video frame with object detection, OCR, and TTS."""
    # Detect books in the frame (pseudo-code)
    book_detections = detect_books(frame)

    results = []
    for detection in book_detections:
        # Extract book region
        x, y, w, h = detection['bbox']
        book_region = frame[y:y+h, x:x+w]

        # Convert region to jpg
        _, img_encoded = cv2.imencode('.jpg', book_region)

        # Send to OCR with TTS endpoint
        url = "http://ocr-api-server:8000/ocr/file"
        files = {"file": ("image.jpg", img_encoded.tobytes(), "image/jpeg")}
        data = {
            "book_type": "novel",
            "tts_endpoint": tts_endpoint
        }

        response = requests.post(url, files=files, data=data)

        if response.status_code == 200:
            result = response.json()
            results.append({
                "detection": detection,
                "ocr_text": result["text"],
                "tts_response": result.get("tts_response")
            })

    return results
```

## Expected TTS Endpoint Format

The TTS endpoint should accept POST requests with JSON body in the following format:

```json
{
  "text": "Text to be synthesized into speech"
}
```

And should return a response with:

```json
{
  "audio_url": "URL to the generated audio file",
  "duration": 12.5,
  "format": "mp3",
  ...other TTS-specific fields
}
```

You may need to adjust the `forward_to_tts` function in `api_service.py` if your TTS service has a different API format.

## API Documentation

When the server is running, visit:

- http://localhost:8000/docs for the interactive Swagger documentation
- http://localhost:8000/redoc for the ReDoc documentation

These interactive documentation pages allow you to test the API directly from the browser.
