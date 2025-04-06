FROM python:3.9-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*


COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Install FastAPI and Uvicorn
RUN pip install --no-cache-dir fastapi uvicorn python-multipart

# Set environment variables
ENV PYTHONPATH=/app

# Preload the OCR models during image build
RUN python -c "from core.book_text_extraction import BookTextExtractor; extractor = BookTextExtractor(languages=['en']); extractor.load_model()"


EXPOSE 8000

CMD ["python", "api/api_service.py"] 
