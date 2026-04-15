FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer cache — only rebuilds on requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir fastapi uvicorn[standard]

# Copy source
COPY src/ ./src/
COPY data/ ./data/
COPY .env.example .env.example

# Expose API port
EXPOSE 8000

# Run the FastAPI app
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
