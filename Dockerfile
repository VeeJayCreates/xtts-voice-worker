# XTTS-v2 serverless worker for RunPod
# Model is BAKED INTO the image at build time -> no network volume, no per-cold-start
# download, zero extra storage cost. Image is ~2GB larger but that's a one-time build.

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    COQUI_TOS_AGREED=1 \
    TTS_HOME=/app/models/tts

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip git ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python

# Torch (CUDA 12.1 wheels) first, then TTS + runtime deps.
# Known-good XTTS-v2 stack. Newer transformers (4.48+/5.x) removed LogitsWarper and
# isin_mps_friendly that coqui-tts 0.24 imports, so transformers is pinned to 4.42.x.
# numpy pinned <2 because numba/librosa in this stack aren't numpy-2 compatible.
RUN pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
RUN pip install --no-cache-dir \
    "numpy<2" \
    "transformers==4.42.4" \
    "tokenizers<0.20" \
    "coqui-tts>=0.24,<0.25" \
    runpod \
    boto3

WORKDIR /app

# Bake the XTTS-v2 model into the image at build time. Downloads to TTS_HOME
# (/app/models/tts) so it's inside the image -> no volume, no runtime download.
RUN python -c "from TTS.api import TTS; TTS('tts_models/multilingual/multi-dataset/xtts_v2')"

COPY handler.py /app/handler.py

CMD ["python", "-u", "handler.py"]
