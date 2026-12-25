FROM python:3.11-slim

WORKDIR /app

# Install system deps for Pillow / git (for CLIP)
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir git+https://github.com/openai/CLIP.git

# Copy application code and safe model artifacts (excludes raw datasets and legacy pickle)
COPY main.py classifier.py agentic_controller.py llm_client.py validators.py species.json ./
COPY data/linear_classifier.npz data/model_config.json data/clip_text_prototypes.npz data/reference_vectors.npz ./data/
COPY reports/ ./reports/
COPY frontend/ ./frontend/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
