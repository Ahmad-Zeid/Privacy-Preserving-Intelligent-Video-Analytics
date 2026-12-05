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
| EC2 `m7i-flex.large` | 2 CPUs, 8 GB, Ubuntu 24.04, 40 GB encrypted disk | A video takes minutes and the models are gigabytes: too big and slow for Lambda. No GPU: the free plan allows none (quota 0) |
| Caddy | HTTPS certificate (Let's Encrypt) for `<address>.sslip.io`, one password | No domain to buy; footage stays private |
| S3 bucket | `code/` releases (git archives), `models/detector.pth` | Deploys and weights without SSH. Versioned, encrypted, private. `uploads/` is deleted after 7 days |
| SSM | Commands to the server, the password (SecureString) | No SSH key, port 22 closed |
| CloudWatch | Logs (14 days), an alarm that **stops the server after 1 idle hour** | It bills by the hour |

## Cost (Frankfurt, on-demand, December 2026)

| Item | Price | Per month |
|---|---|---|
| Server `m7i-flex.large` | $0.1147 per hour while running | $84 if always on |
| Disk, 40 GB gp3 | $0.0952 per GB-month | $3.81, also while stopped |
| Fixed public address | $0.005 per hour | $3.65, also while stopped |
| S3, logs, alarm, password | a few GB, small logs | under $1 |
| Data out | first 100 GB a month free | $0 |

| How it's used | Per month |
|---|---|
| Stopped all month | about **$8** |
| Used about 2 hours a working day, stopping itself after | about **$13** |
| Always on | about **$92** |

The account's free-plan credits (about $150, until March 2027) pay for this. On the free plan, the
account closes when the credits run out, so keep the idle stop on. Faster: a GPU server
(`g4dn.xlarge`, $0.658/hour) needs a paid plan, a GPU quota request and a CUDA image.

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
