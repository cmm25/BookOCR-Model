FROM python:3.9-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install fastapi uvicorn gunicorn python-multipart requests


COPY bookocr /app/bookocr
COPY setup.py .


RUN pip install -e .

# Pre-download EasyOCR models
RUN python -c "from easyocr import Reader; reader = Reader(['en'])"
EXPOSE 8000
CMD ["gunicorn", "bookocr.api.api_service:app", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8000"] 