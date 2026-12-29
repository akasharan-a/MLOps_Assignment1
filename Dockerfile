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

# Run FastAPI with Uvicorn (uses Render's $PORT if set, defaults to 8200)
CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8200}"]
