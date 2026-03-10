FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app

# System dependencies for opencv
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1-mesa-glx libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies (skip dev-only packages)
COPY requirements.txt .
RUN pip install --no-cache-dir \
    fastapi>=0.100.0 \
    "uvicorn[standard]>=0.22.0" \
    transformers>=4.30.0 \
    albumentations>=1.3.0 \
    opencv-python>=4.7.0 \
    Pillow>=9.0.0 \
    PyYAML>=6.0 \
    scikit-learn>=1.2.0 \
    pandas>=1.5.0 \
    tqdm>=4.65.0

# Copy source code
COPY api/ api/
COPY pipeline/ pipeline/
COPY router/ router/
COPY models/ models/
COPY data/ data/
COPY training/ training/
COPY evaluation/ evaluation/
COPY configs/ configs/
COPY scripts/ scripts/
COPY setup.py .

# Create mount points for checkpoints
RUN mkdir -p experiments pretrained

# Environment variables
ENV PIPELINE_CONFIG=configs/pipeline.yaml
ENV PORT=8000
ENV LOG_LEVEL=info

EXPOSE 8000

CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --log-level ${LOG_LEVEL}
