# Running the system on AWS

One server in **Frankfurt** (`eu-central-1`, the closest region to Lebanon) runs the API, the dashboard
and the whole pipeline. Everything is described in `terraform/` and created with **OpenTofu**:
HashiCorp's Terraform registry is blocked in Lebanon, and OpenTofu reads the same files.

```
browser ──HTTPS + password──► Caddy ──► app (API, dashboard, pipeline)   one EC2 server, Docker
                                         │
                       S3: code releases, fine-tuned weights     CloudWatch: logs, idle alarm
```

| Piece | What | Why |
|---|---|---|
| EC2 `g4dn.xlarge` | NVIDIA T4 GPU, 4 CPUs, 16 GB, Ubuntu 24.04 with NVIDIA drivers, 100 GB encrypted disk (`m7i-flex.large`: the CPU version, 60 GB) | A video takes minutes and the models are gigabytes: too big and slow for Lambda. No GPU: the free plan allows none (quota 0) |
| Caddy | HTTPS certificate (Let's Encrypt) for `<address>.sslip.io`, one password | No domain to buy; footage stays private |
| S3 bucket | `code/` releases (git archives), `models/detector.pth` | Deploys and weights without SSH. Versioned, encrypted, private. `uploads/` is deleted after 7 days |
| SSM | Commands to the server, the password (SecureString) | No SSH key, port 22 closed |
| CloudWatch | Logs (14 days), an alarm that **stops the server after 1 idle hour** | It bills by the hour |
| Results | On the server's disk, with a copy in S3 `jobs/` that a new server restores. Delete a video in the dashboard; S3 deletes copies after 30 days | Survives the GPU switch; doesn't keep footage forever |

## Cost (Frankfurt, on-demand, December 2026)

| Item | Price | Per month |
|---|---|---|
| Server `m7i-flex.large` | $0.1147 per hour while running | $84 if always on |
| Disk, 60 GB gp3 | $0.0952 per GB-month | $5.71, also while stopped |
| Fixed public address | $0.005 per hour | $3.65, also while stopped |
| S3, logs, alarm, password | a few GB, small logs | under $1 |
| Data out | first 100 GB a month free | $0 |

| How it's used | Per month |
|---|---|
| Stopped all month | about **$10** |
| Used about 2 hours a working day, stopping itself after | about **$15** |
| Always on | about **$94** |

The account's credits (about $150) pay for this first; after that, the card. The account is on the paid
plan, so nothing stops by itself except the idle alarm: keep it on.

**Switching to a GPU** (an NVIDIA T4, `g4dn.xlarge`, $0.658/hour while running, about 5 times faster),
once AWS approves the GPU quota (Service Quotas → EC2 → "Running On-Demand G and VT instances", 4):

```bash
cd serving/deploy/terraform
tofu apply -var instance_type=g4dn.xlarge -replace=aws_instance.server
cd ../../.. && serving/deploy/aws.sh deploy <tag>   # update.sh sees the GPU and builds for CUDA
```

The address and password stay the same. Going back: the same with `-var instance_type=m7i-flex.large`.

## Set it up (once)

```bash
brew install opentofu awscli                 # the AWS CLI must already be logged in (aws configure)
cd serving/deploy/terraform
tofu init && tofu apply                      # creates everything; ~1 minute
cd ../../.. && git tag v1-demo && git push origin v1-demo
serving/deploy/aws.sh deploy v1-demo         # the first build takes ~10 minutes
serving/deploy/aws.sh status                 # the address, user and how to see the password
```

The state file (`terraform/terraform.tfstate`) holds the password: it is git-ignored and stays on the
computer that ran `tofu apply`. To remove everything: `tofu destroy`.

## Day to day

| Command | Does |
|---|---|
| `serving/deploy/aws.sh deploy v2` | Puts a release (a git tag) live. Deploy tags, not branches, so the dashboard shows which code ran |
| `serving/deploy/aws.sh weights best.pth` | Uses a fine-tuned RF-DETR checkpoint (`checkpoint_best_total.pth` from training) and restarts. `--none`: back to COCO weights |
| `serving/deploy/aws.sh start` / `stop` | The idle alarm stops it after an hour without work; start it before a demo |
| `serving/deploy/aws.sh logs` | Last hour of logs |

**Weights:** training happens on Colab or RunPod, never on this server. The server only runs the model:
COCO weights download by themselves on first use; a fine-tuned checkpoint goes to S3 with
`aws.sh weights`. Before using the 13-class model, add the new classes to `configs/perception.yaml`
(`detector.classes` and a `tracking.groups` group), or the tracker drops them. That file is joint:
Team 2 reads every non-person class as an object someone can own.

**Speed:** measure it, don't assume it: the dashboard shows frames per second for every video. On 2 CPUs,
expect a minute of video to take several minutes.

## GPU computer for labeling and training (P1)

An NVIDIA L40S (48 GB, `g6e.xlarge`, about $2.33 an hour in Frankfurt) that VS Code works on directly.
It has no open port: VS Code reaches it over SSH carried by Session Manager. It shares the GPU quota
with the server (4 vCPUs = one GPU machine), so only one of them runs at a time.

Once, on your computer:

```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/faceblind-train          # the key VS Code logs in with
brew install --cask session-manager-plugin                      # or AWS's bundle installer, no sudo
tofu -chdir=serving/deploy/terraform apply -var train_instance_type=g6e.xlarge \
  -var train_ssh_key="$(cat ~/.ssh/faceblind-train.pub)"
serving/deploy/aws.sh train-ssh                                 # adds "faceblind-train" to ~/.ssh/config
```

Pass the same two `-var`s to every later `tofu apply`, or the computer is deleted with its files.
The code goes to `~/faceblind` (clone it there), its packages to `~/faceblind/.venv`:
`uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[perception]" "rfdetr[train]" ipykernel`,
then PyTorch's CUDA 12.6 build (the newest default build fails in cuDNN on this image):
`uv pip install --python .venv/bin/python --reinstall-package torch --reinstall-package torchvision torch torchvision --index-url https://download.pytorch.org/whl/cu126`.

Each time: `serving/deploy/aws.sh stop` (the server, if running), `serving/deploy/aws.sh train-start`,
then VS Code → Remote-SSH: Connect to Host → `faceblind-train`, open `~/faceblind`, run the notebook
`notebooks/team1/wh-rfdetr-pseudolabel.ipynb` with the `.venv` kernel. A notebook stops when VS Code
loses the connection for long (laptop asleep): for hours-long steps, run the same command in a `tmux`
terminal on the computer instead, which keeps going. The computer stops itself after an idle hour (`train-stop` stops it now); its disk
(150 GB, about $15 a month) keeps the files.
