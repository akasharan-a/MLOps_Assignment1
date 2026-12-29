FROM python:3.13-slim

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, API code, and trained model artifacts
COPY src/ ./src/
COPY data/ ./data/
COPY api/ ./api/
COPY models/ ./models/

EXPOSE 8200

# Run FastAPI with Uvicorn
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8200"]
