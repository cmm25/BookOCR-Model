FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install fastapi uvicorn gunicorn python-multipart requests

# Copy application code
COPY bookocr /app/bookocr
COPY setup.py .

# Install the package in development mode
RUN pip install -e .

# Pre-download EasyOCR models
RUN python -c "from easyocr import Reader; reader = Reader(['en'])"

EXPOSE 8000

# Use gunicorn for production deployment
CMD ["gunicorn", "bookocr.api.api_service:app", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8000"]
