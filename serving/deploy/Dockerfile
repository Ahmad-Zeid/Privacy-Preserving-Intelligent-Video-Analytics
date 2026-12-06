# The API and dashboard with the whole pipeline. Build from the repo root:
#   docker build -f serving/deploy/Dockerfile .
# CPU by default; on a GPU server update.sh passes TORCH_INDEX=https://download.pytorch.org/whl/cu126
FROM python:3.12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG ONNXRUNTIME=onnxruntime

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 FACEBLIND_HOST=0.0.0.0
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# PyTorch for the server's hardware: the CPU build is several GB smaller than the CUDA one.
RUN pip install torch torchvision --index-url ${TORCH_INDEX}

# Dependencies first, in their own layer, so a code change doesn't reinstall them.
COPY pyproject.toml ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['perception'] + p['optional-dependencies']['serving']))" \
    > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt
# On a GPU server, head-finding (RTMPose, through onnxruntime) runs on the GPU too.
RUN if [ "$ONNXRUNTIME" != onnxruntime ]; then pip uninstall -y onnxruntime && pip install "$ONNXRUNTIME"; fi

COPY . .
RUN pip install --no-deps -e .

EXPOSE 8000
CMD ["python", "-m", "serving.api"]
