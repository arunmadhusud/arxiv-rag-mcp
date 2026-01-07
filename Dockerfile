FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for unstructured[pdf]
RUN apt-get update && apt-get install -y \
    poppler-utils \
    tesseract-ocr \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (layer caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY server.py utils.py ./

# Expose port
EXPOSE 8080

CMD ["python", "server.py"]