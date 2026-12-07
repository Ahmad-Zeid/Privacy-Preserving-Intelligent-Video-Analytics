# Face-blind video analytics on AWS: one CPU server behind HTTPS with a password, models and code in
# S3, logs in CloudWatch, and an alarm that stops the server when it has been idle (to save credits).
# Guide: serving/deploy/README.md.

terraform {
  required_version = ">= 1.6"
  # State (resource ids and the password) stays on the computer that ran `tofu apply`, git-ignored.
  backend "local" {}
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 6.0" }
    random = { source = "hashicorp/random", version = "~> 3.6" }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = "faceblind-va", ManagedBy = "terraform" }
  }
}

data "aws_caller_identity" "me" {}

locals {
  gpu = can(regex("^(g|p)[0-9]", var.instance_type)) # g4dn.xlarge, g6.xlarge, ...
}

data "aws_ami" "ubuntu" { # CPU servers: plain Ubuntu 24.04
  most_recent = true
  owners      = ["099720109477"] # Canonical
  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }
}

data "aws_ami" "gpu" { # GPU servers: Ubuntu 24.04 with NVIDIA drivers, Docker and the container toolkit
  most_recent = true
  owners      = ["amazon"]
  filter {
    name   = "name"
    values = ["Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*"]
  }
}

resource "random_id" "suffix" {
  byte_length = 4
}

# ---------------------------------------------------------------- S3: code releases and model weights
resource "aws_s3_bucket" "main" {
  bucket = "faceblind-va-${data.aws_caller_identity.me.account_id}-${random_id.suffix.hex}"
}

resource "aws_s3_bucket_public_access_block" "main" {
  bucket                  = aws_s3_bucket.main.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "main" {
  bucket = aws_s3_bucket.main.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
  }
}

resource "aws_s3_bucket_versioning" "main" {
  bucket = aws_s3_bucket.main.id
  versioning_configuration { status = "Enabled" } # replaced weights can be brought back
}

resource "aws_s3_bucket_lifecycle_configuration" "main" {
  bucket = aws_s3_bucket.main.id
  rule {
    id     = "uploads-7-days" # privacy: raw video (faces visible) never stays longer
    status = "Enabled"
    filter { prefix = "uploads/" }
    expiration { days = 7 }
    noncurrent_version_expiration { noncurrent_days = 1 }
  }
  rule {
    id     = "results-30-days" # copies of processed videos (head-blurred); delete them sooner in the dashboard
    status = "Enabled"
    filter { prefix = "jobs/" }
    expiration { days = 30 }
    noncurrent_version_expiration { noncurrent_days = 1 }
  }
  rule {
    id     = "old-versions-30-days"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration { noncurrent_days = 30 }
  }
}

# ---------------------------------------------------------------- password, logs
resource "random_password" "dashboard" {
  length  = 20
  special = false
}

resource "aws_ssm_parameter" "dashboard_password" {
  name  = "/faceblind-va/dashboard-password"
  type  = "SecureString"
  value = random_password.dashboard.result
}

resource "aws_cloudwatch_log_group" "main" {
  name              = "/faceblind-va/server"
  retention_in_days = 14
}

# ---------------------------------------------------------------- what the server may do
resource "aws_iam_role" "server" {
  name = "faceblind-va-server"
  assume_role_policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "ec2.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
}

resource "aws_iam_role_policy_attachment" "ssm" { # remote commands without SSH or open ports
  role       = aws_iam_role.server.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy" "server" {
  name = "faceblind-va-server"
  role = aws_iam_role.server.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = ["s3:ListBucket"], Resource = aws_s3_bucket.main.arn },
      { Effect = "Allow", Action = ["s3:GetObject"], Resource = "${aws_s3_bucket.main.arn}/*" },
      { Effect = "Allow", Action = ["s3:PutObject", "s3:DeleteObject"], Resource = "${aws_s3_bucket.main.arn}/jobs/*" },
      { Effect = "Allow", Action = ["ssm:GetParameter"], Resource = aws_ssm_parameter.dashboard_password.arn },
      { Effect = "Allow", Action = ["logs:CreateLogStream", "logs:PutLogEvents"], Resource = "${aws_cloudwatch_log_group.main.arn}:*" },
    ]
  })
}

resource "aws_iam_instance_profile" "server" {
  name = "faceblind-va-server"
  role = aws_iam_role.server.name
}

# ---------------------------------------------------------------- network
resource "aws_security_group" "server" {
  name        = "faceblind-va-server"
  description = "HTTPS (and HTTP for the certificate) only; no SSH"
  ingress {
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = var.allowed_cidrs
  }
  ingress {
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"] # Let's Encrypt checks the domain over HTTP; Caddy redirects to HTTPS
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_eip" "server" {
  domain = "vpc"
}

locals {
  # A free hostname that points to the server's address, so Caddy can get an HTTPS certificate.
  domain = "${replace(aws_eip.server.public_ip, ".", "-")}.sslip.io"
}

# ---------------------------------------------------------------- the server
resource "aws_instance" "server" {
  ami                         = local.gpu ? data.aws_ami.gpu.id : data.aws_ami.ubuntu.id
  instance_type               = var.instance_type
  iam_instance_profile        = aws_iam_instance_profile.server.name
  vpc_security_group_ids      = [aws_security_group.server.id]
  user_data_replace_on_change = false

  root_block_device {
    volume_type = "gp3"
    volume_size = local.gpu ? max(var.disk_gb, 100) : var.disk_gb # the GPU image alone needs 75 GB
    encrypted   = true
  }

  metadata_options {
    http_tokens                 = "required" # IMDSv2 only
    http_put_response_hop_limit = 2          # containers may reach it (awslogs)
  }

  user_data = templatefile("${path.module}/user_data.sh.tftpl", {
    bucket         = aws_s3_bucket.main.id
    region         = var.region
    domain         = local.domain
    dash_user      = var.dashboard_user
    password_param = aws_ssm_parameter.dashboard_password.name
    log_group      = aws_cloudwatch_log_group.main.name
    update_script  = filebase64("${path.module}/../update.sh")
  })

  tags = { Name = "faceblind-va-server" }

  lifecycle {
    # A newer image must not replace a running server. Switching CPU <-> GPU needs the other image:
    #   tofu apply -var instance_type=g4dn.xlarge -replace=aws_instance.server
    # user_data only runs on first boot: deploys install the latest update.sh from the release.
    ignore_changes = [ami, user_data]
  }
}

resource "aws_eip_association" "server" {
  instance_id   = aws_instance.server.id
  allocation_id = aws_eip.server.id
}

# Stop the server when it has done nothing for a while: it bills by the hour, and the disk and
# address stay. Start it again with: serving/deploy/aws.sh start
resource "aws_cloudwatch_metric_alarm" "idle_stop" {
  alarm_name          = "faceblind-va-idle-stop"
  alarm_description   = "Stops the server after ${var.idle_stop_minutes} minutes below 5% CPU"
  namespace           = "AWS/EC2"
  metric_name         = "CPUUtilization"
  dimensions          = { InstanceId = aws_instance.server.id }
  statistic           = "Average"
  period              = 300
  evaluation_periods  = var.idle_stop_minutes / 5
  threshold           = 5
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = ["arn:aws:automate:${var.region}:ec2:stop"]
}
