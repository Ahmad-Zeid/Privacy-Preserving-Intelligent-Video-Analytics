# The API and dashboard with the whole pipeline, CPU only. Build from the repo root:
#   docker build -f serving/deploy/Dockerfile .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 FACEBLIND_HOST=0.0.0.0
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# CPU-only PyTorch: the server has no GPU, and the CUDA build is several GB bigger.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Dependencies first, in their own layer, so a code change doesn't reinstall them.
COPY pyproject.toml ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['perception'] + p['optional-dependencies']['serving']))" \
    > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt

COPY . .
RUN pip install --no-deps -e .

EXPOSE 8000
CMD ["python", "-m", "serving.api"]
