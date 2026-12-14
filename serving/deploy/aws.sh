#!/bin/bash
# Everything after `tofu apply`, from your computer (needs the AWS CLI, OpenTofu and this repo):
#
#   serving/deploy/aws.sh deploy v1-demo     put a git tag (or commit) live on the server
#   serving/deploy/aws.sh weights best.pth   use a fine-tuned RF-DETR checkpoint, then redeploy
#   serving/deploy/aws.sh weights --none     back to the COCO-pretrained detector
#   serving/deploy/aws.sh weights reid model.pth        fine-tuned DINOv2 re-ID (--none: frozen)
#   serving/deploy/aws.sh weights ownership model.pt    Team 2 ownership model (--none: pipeline.yaml / rules)
#   serving/deploy/aws.sh weights actions best.pt       Team 2 keypoint action model (--none: no action evidence)
#   serving/deploy/aws.sh start | stop       the server stops itself after an idle hour
#   serving/deploy/aws.sh status             state, address and the release that is live
#   serving/deploy/aws.sh logs               the last log lines from CloudWatch
#   serving/deploy/aws.sh train-ssh          once: VS Code's "faceblind-train" host (train.tf)
#   serving/deploy/aws.sh train-start | train-stop   the GPU computer for labeling and training
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
tf() { tofu -chdir=serving/deploy/terraform output -raw "$1"; }
BUCKET=$(tf bucket)
ID=$(tf instance_id)
export AWS_DEFAULT_REGION=$(tf region)

TRAIN=$(tf train_instance_id 2>/dev/null || true)

state() { aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].State.Name' --output text; }

start() {
  if [ "$(state)" != running ]; then
    aws ec2 start-instances --instance-ids "$ID" >/dev/null
    echo "starting the server..."
    aws ec2 wait instance-status-ok --instance-ids "$ID"
  fi
  until aws ssm describe-instance-information --filters "Key=InstanceIds,Values=$ID" \
      --query 'InstanceInformationList[0].PingStatus' --output text | grep -q Online; do sleep 5; done
}

# The server's update script comes from the release itself, so a deploy can change how deploys work.
INSTALL_UPDATE='cloud-init status --wait >/dev/null; . /opt/faceblind/settings.env; r=$(aws s3 cp s3://$BUCKET/code/current.txt -); aws s3 cp s3://$BUCKET/code/$r.tar.gz - | tar xzO serving/deploy/update.sh > /usr/local/bin/faceblind-update; chmod +x /usr/local/bin/faceblind-update'

run_update() { # run faceblind-update on the server and show what it printed
  local cmd params
  params=$(python3 -c 'import json, sys; print(json.dumps({"commands": [sys.argv[1]]}))' \
    "$INSTALL_UPDATE; /usr/local/bin/faceblind-update > /var/log/faceblind-update.log 2>&1; s=\$?; tail -n 40 /var/log/faceblind-update.log; exit \$s")
  cmd=$(aws ssm send-command --instance-ids "$ID" --document-name AWS-RunShellScript \
    --timeout-seconds 3600 --parameters "$params" \
    --query Command.CommandId --output text)
  echo "updating the server (a first build takes about 10 minutes)..."
  until [[ $(aws ssm get-command-invocation --command-id "$cmd" --instance-id "$ID" \
      --query Status --output text) =~ ^(Success|Failed|Cancelled|TimedOut)$ ]]; do sleep 10; done
  aws ssm get-command-invocation --command-id "$cmd" --instance-id "$ID" \
    --query '[Status, StandardOutputContent]' --output text | tail -n 15
}

case "${1:-}" in
  deploy)
    ref=${2:?which git tag or commit? e.g. v1-demo}
    sha=$(git rev-parse --short "$ref^{commit}")
    name="$ref-$sha"
    git archive --format=tar.gz "$ref" | aws s3 cp - "s3://$BUCKET/code/$name.tar.gz"
    echo "$name" | aws s3 cp - "s3://$BUCKET/code/current.txt"
    start && run_update ;;
  weights)
    kind=detector; key=detector.pth
    case "${2:-}" in
      detector) kind=detector; key=detector.pth; shift ;;
      reid) kind=reid; key=reid.pth; shift ;;
      ownership) kind=ownership; key=ownership.pt; shift ;;
      actions) kind=actions; key=actions.pt; shift ;;
    esac
    if [ "${2:-}" = "--none" ]; then aws s3 rm "s3://$BUCKET/models/$key"
    else aws s3 cp "${2:?path to the $kind weights file}" "s3://$BUCKET/models/$key"; fi
    start && run_update ;;
  start) start && echo "running: $(tf url)" ;;
  stop) aws ec2 stop-instances --instance-ids "$ID" >/dev/null && echo "stopping" ;;
  status)
    echo "server:  $(state)"
    echo "url:     $(tf url)   user: $(tf dashboard_user)   password: tofu -chdir=serving/deploy/terraform output -raw dashboard_password"
    echo "release: $(aws s3 cp "s3://$BUCKET/code/current.txt" - 2>/dev/null || echo none)"
    echo "weights: $(aws s3 ls "s3://$BUCKET/models/detector.pth" >/dev/null 2>&1 && echo fine-tuned || echo COCO-pretrained)"
    echo "re-ID:   $(aws s3 ls "s3://$BUCKET/models/reid.pth" >/dev/null 2>&1 && echo fine-tuned || echo frozen)"
    echo "owners:  $(aws s3 ls "s3://$BUCKET/models/ownership.pt" >/dev/null 2>&1 && echo trained model || echo rules)"
    echo "actions: $(aws s3 ls "s3://$BUCKET/models/actions.pt" >/dev/null 2>&1 && echo keypoint model || echo none)" ;;
  logs) aws logs tail /faceblind-va/server --since 1h ;;
  train-ssh)
    [ -n "$TRAIN" ] || { echo "no training computer: see serving/deploy/terraform/train.tf"; exit 1; }
    if ! grep -q "Host faceblind-train" ~/.ssh/config 2>/dev/null; then
      cat >> ~/.ssh/config <<EOF

Host faceblind-train
  HostName $TRAIN
  User ubuntu
  IdentityFile ~/.ssh/faceblind-train
  ProxyCommand sh -c 'PATH=\$HOME/.local/sessionmanagerplugin/bin:/opt/homebrew/bin:/usr/local/bin:\$PATH; aws ssm start-session --region $AWS_DEFAULT_REGION --target %h --document-name AWS-StartSSHSession --parameters portNumber=%p'
EOF
    fi
    echo "VS Code: Remote-SSH: Connect to Host... -> faceblind-train" ;;
  train-start)
    if [ "$(state)" = running ]; then
      echo "the server is running and uses the GPU quota: serving/deploy/aws.sh stop, then try again"; exit 1
    fi
    aws ec2 start-instances --instance-ids "$TRAIN" >/dev/null
    echo "starting the training computer (about a minute)..."
    aws ec2 wait instance-running --instance-ids "$TRAIN"
    until aws ssm describe-instance-information --filters "Key=InstanceIds,Values=$TRAIN" \
        --query 'InstanceInformationList[0].PingStatus' --output text | grep -q Online; do sleep 5; done
    echo "ready: in VS Code, connect to faceblind-train" ;;
  train-stop) aws ec2 stop-instances --instance-ids "$TRAIN" >/dev/null && echo "stopping (files are kept)" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
