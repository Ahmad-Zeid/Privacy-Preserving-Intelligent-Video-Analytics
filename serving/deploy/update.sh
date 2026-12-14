#!/bin/bash
# Runs ON the server (installed by Terraform as /usr/local/bin/faceblind-update; aws.sh deploy calls it).
# Takes the release named in s3://BUCKET/code/current.txt, the weights in s3://BUCKET/models/,
# rebuilds the containers and restarts them. Safe to run again.
set -euo pipefail
source /opt/faceblind/settings.env
export AWS_DEFAULT_REGION="$REGION"

release=$(aws s3 cp "s3://$BUCKET/code/current.txt" - | tr -d '[:space:]')
echo "release: $release"
rm -rf /opt/faceblind/app.new && mkdir -p /opt/faceblind/app.new
aws s3 cp "s3://$BUCKET/code/$release.tar.gz" - | tar xz -C /opt/faceblind/app.new
rm -rf /opt/faceblind/app.old
[ -d /opt/faceblind/app ] && mv /opt/faceblind/app /opt/faceblind/app.old
mv /opt/faceblind/app.new /opt/faceblind/app

mkdir -p /opt/faceblind/models
aws s3 sync "s3://$BUCKET/models/" /opt/faceblind/models/ --delete
# Each trained model is optional: without its file the pipeline uses the default (and run.json says so).
weights="" reid="" ownership="" actions=""
[ -f /opt/faceblind/models/detector.pth ] && weights=/models/detector.pth
[ -f /opt/faceblind/models/reid.pth ] && reid=/models/reid.pth
[ -f /opt/faceblind/models/ownership.pt ] && ownership=/models/ownership.pt
[ -f /opt/faceblind/models/actions.pt ] && actions=/models/actions.pt
echo "detector weights: ${weights:-COCO-pretrained}"
echo "re-ID weights: ${reid:-frozen DINOv2}"
echo "ownership model: ${ownership:-configs/ownership/pipeline.yaml, else rules}"
echo "actions model: ${actions:-none (no action evidence)}"

password=$(aws ssm get-parameter --name "$PASSWORD_PARAM" --with-decryption --query Parameter.Value --output text)
hash=$(docker run --rm caddy:2 caddy hash-password --plaintext "$password")
cd /opt/faceblind/app/serving/deploy
cat > .env <<ENV
DOMAIN='$DOMAIN'
DASH_USER='$DASH_USER'
DASH_HASH='$hash'
DETECTOR_WEIGHTS='$weights'
REID_WEIGHTS='$reid'
OWNERSHIP_MODEL='$ownership'
ACTIONS_MODEL='$actions'
MODELS_DIR='/opt/faceblind/models'
RELEASE='$release'
RESULTS_BUCKET='$BUCKET'
LOG_GROUP='$LOG_GROUP'
AWS_REGION='$REGION'
ENV
files=(-f compose.yml -f compose.aws.yml)
if nvidia-smi >/dev/null 2>&1; then # GPU server: CUDA PyTorch and the GPU in the container
  echo "TORCH_INDEX='https://download.pytorch.org/whl/cu126'" >> .env
  echo "ONNXRUNTIME='onnxruntime-gpu==1.22.0'" >> .env # CUDA 12 like PyTorch; newer ones need CUDA 13 and fall back to CPU
  files+=(-f compose.gpu.yml)
  echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
fi
docker compose "${files[@]}" up -d --build --remove-orphans
docker image prune -f >/dev/null
echo "running release $release at https://$DOMAIN"
