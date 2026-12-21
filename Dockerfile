# Works locally and as a Hugging Face Space (Docker SDK), which serves port 7860.
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ROUTEWISE_LOG_DIR=/tmp/logs \
    HF_HOME=/tmp/hf

# CPU-only torch keeps the image small; the small router doesn't need a GPU.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[router]"

COPY app ./app

# Spaces run the container as a non-root user.
RUN useradd -m -u 1000 user
USER user

EXPOSE 7860
CMD ["python", "app/app.py"]
