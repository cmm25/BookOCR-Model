# Deploying BookOCR API to Render.com

This guide provides detailed, step-by-step instructions for deploying the BookOCR API service to Render.com for production use.

## Prerequisites

1. A GitHub repository containing the BookOCR project
2. A Render.com account (free tier works for initial deployment)

## Step-by-Step Deployment Process

### Step 1: Prepare Repository Structure

Ensure the repository includes these critical files:

- `bookocr/api/Dockerfile` - Contains optimized container configuration
- `bookocr/api/api_service.py` - The FastAPI implementation
- `requirements.txt` - All necessary dependencies
- `setup.py` - Package installation configuration

### Step 2: Create a New Web Service on Render

1. Log in to Render.com
2. Navigate to the Dashboard and click "New" → "Web Service"
3. Connect the GitHub repository with the BookOCR project
4. Configure the service with these settings:
   - **Name**: `bookocr-api` (or preferred service name)
   - **Environment**: Docker
   - **Branch**: `main` (or deployment branch)
   - **Docker Command**: Leave blank (uses CMD from Dockerfile)

### Step 3: Configure Environment Variables

Add these environment variables for optimal performance:

- `WORKERS`: `2` (for 512MB RAM) or `4` (for 1GB+ RAM)
- `LOG_LEVEL`: `info` (use `debug` for troubleshooting, `warning` for production)
- `PYTHONUNBUFFERED`: `1` (ensures logs are output in real-time)

### Step 4: Select Resource Allocation

Based on research results, select the appropriate plan:

- **Initial Testing**: Free plan (512MB RAM, shared CPU)
- **Low-traffic Production**: Starter plan (1GB RAM, more consistent performance)
- **High-performance Production**: Standard plan (2GB RAM, no spin-down)

### Step 5: Deploy and Monitor

1. Click "Create Web Service" to begin deployment
2. Monitor the build logs in real-time:
   - Model download progress (~300MB for English)
   - Package installation completion
   - Service startup confirmation

### Step 6: Verify Deployment

Test the API with these endpoints:

1. **Documentation**: `https://{service-name}.onrender.com/docs`
2. **Health Check**: `https://{service-name}.onrender.com/health`
3. **API Test**: Use the POST endpoint with a sample image:

```bash
curl -X POST "https://{service-name}.onrender.com/ocr/file" \
  -H "accept: application/json" \
  -F "file=@sample.jpg" \
  -F "book_type=novel"
```

## Integration with Object Detection Systems

### Integration Steps

1. Obtain the API endpoint: `https://{service-name}.onrender.com/ocr/file`
2. Configure the object detection system to send images to this endpoint
3. Process the JSON response to extract text and bounding box information

### Sample Integration Code

```python
import requests
import cv2
import json

def send_detected_book_to_ocr(image_np, tts_endpoint=None):
    """Send a detected book image to the BookOCR API."""
    # Convert numpy array to bytes
    _, img_encoded = cv2.imencode('.jpg', image_np)
    img_bytes = img_encoded.tobytes()

    # Prepare the request
    url = "https://{service-name}.onrender.com/ocr/file"
    files = {"file": ("image.jpg", img_bytes, "image/jpeg")}
    data = {"book_type": "novel"}

    if tts_endpoint:
        data["tts_endpoint"] = tts_endpoint

    # Send the request
    response = requests.post(url, files=files, data=data)

    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None
```

## Performance Considerations

### Resource Management

The BookOCR API resource usage has been analyzed under different loads:

| Traffic Level | Images/minute | Recommended Plan | Memory | Workers |
| ------------- | ------------- | ---------------- | ------ | ------- |
| Low           | 1-5           | Free             | 512MB  | 1       |
| Medium        | 6-20          | Starter          | 1GB    | 2       |
| High          | 21-60         | Standard         | 2GB    | 4       |

### Cold Start Optimization

The Docker image is configured to pre-download EasyOCR models during build, which significantly reduces cold start times. However, initial startup after inactivity periods will still require 20-30 seconds on the free plan.

### Production Recommendations

For consistent production performance:

- Use the Starter plan ($7/month) or higher
- Enable health check pings to prevent spin-down
- Configure appropriate timeout settings in the calling application

## Troubleshooting

### Common Issues and Solutions

| Issue                  | Cause                      | Solution                            |
| ---------------------- | -------------------------- | ----------------------------------- |
| Timeout Error          | Service cold start         | Set longer timeout in client (45s)  |
| Memory Error           | Insufficient RAM           | Upgrade plan or reduce worker count |
| Model Download Failure | Network issue during build | Trigger manual rebuild              |
| 403/404 Error          | Incorrect endpoint URL     | Verify the correct service URL      |
