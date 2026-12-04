# SaladCloud container image for the Z-Image Turbo pipeline (AMD64).
# Model weights are NOT baked in: they download from Hugging Face at
# container start into the HF cache on local disk.
# No secrets in the image: Telegram credentials arrive via Salad
# environment variables at runtime.
FROM docker.io/pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_XET=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/tmp/hf_cache

# Same dependency spec as the verified Modal port
# (torch 2.6.0 already provided by the base image).
RUN pip install --no-cache-dir \
    "diffusers>=0.37.0" \
    "transformers>=4.57.0,<5.0.0" \
    "jinja2>=3.1.6" \
    "accelerate>=1.1.0" \
    "peft>=0.14.0" \
    "safetensors>=0.4.5" \
    "Pillow>=10.4.0"

WORKDIR /app
COPY run.py /app/run.py

CMD ["python", "/app/run.py"]
