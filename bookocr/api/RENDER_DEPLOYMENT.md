# Deploying BookOCR API to Render.com

This guide walks you through deploying the BookOCR API service to Render.com for 24/7 access.

## Prerequisites

1. A GitHub repository containing your BookOCR project
2. A Render.com account (free tier is sufficient)

## Step 1: Prepare Your Repository

Ensure your repository includes:
- The complete BookOCR package
- The `bookocr/api/Dockerfile` file
- All necessary requirements

## Step 2: Create a New Web Service on Render

1. Log in to your Render.com account
2. Click on the "New +" button and select "Web Service"
3. Connect your GitHub repository (or use the public repository URL)
4. Configure the service:
   - **Name**: `bookocr-api` (or your preferred name)
   - **Environment**: Docker
   - **Branch**: `main` (or your main branch)
   - **Root Directory**: The directory containing your Dockerfile (e.g., `/` if at root)
   - **Docker Command**: Leave blank (will use the CMD from Dockerfile)

## Step 3: Configure Environment Variables

Under the "Environment" section, add any necessary environment variables:

- `PYTHON_VERSION`: `3.9` (recommended)
- `PORT`: `8000`

## Step 4: Set Resource Allocation

For the free tier:

- Select the "Free" plan
- This provides 512 MB RAM and shared CPU

## Step 5: Review and Create

1. Review all settings
2. Click "Create Web Service"

Render will now:

1. Clone your repository
2. Build the Docker image using your Dockerfile
3. Deploy the container
4. Provide a public URL (e.g., `https://bookocr-api.onrender.com`)

## Step 6: Monitor the Deployment

1. Monitor the build logs on the Render dashboard
2. Once deployed, test your API by visiting:
   - `https://your-app-name.onrender.com/docs` for Swagger UI
   - `https://your-app-name.onrender.com/` for the root endpoint

## Step 7: Share the Endpoint with Object Detection Team

Provide the object detection team with:

1. The base URL of your deployed API: `https://your-app-name.onrender.com`
2. The specific endpoint for OCR: `https://your-app-name.onrender.com/ocr/file`
3. A code example for integration:

```python
import requests

def send_detected_book_to_ocr(image_path, tts_endpoint=None):
    """Send a detected book image to the BookOCR API."""
    url = "https://your-app-name.onrender.com/ocr/file"

    with open(image_path, "rb") as f:
        data = {"book_type": "novel"}
        if tts_endpoint:
            data["tts_endpoint"] = tts_endpoint

        response = requests.post(
            url,
            files={"file": f},
            data=data
        )

        if response.status_code == 200:
            return response.json()
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
            return None
```

## Important Notes

1. **Free Tier Limitations**:

   - The free tier on Render spins down after 15 minutes of inactivity
   - The first request after inactivity may take ~30 seconds to spin up
   - Limited to 750 hours per month of active time (enough for continuous use)

2. **Upgrading**:

   - If you need better performance, consider upgrading to a paid plan
   - The "Starter" plan ($7/month) provides 1GB RAM and no spin-down

3. **Monitoring**:
   - Use Render's dashboard to monitor your service's logs and metrics
   - Set up notifications for build failures or service outages

## Troubleshooting

- **Build fails**: Check the build logs for specific errors
- **API not responding**: Check if your service has spun down due to inactivity
- **Memory issues**: Consider upgrading to a plan with more RAM
- **Slow responses**: The first request after inactivity will be slow; subsequent requests should be faster
