# A GPU computer for P1's labeling and training, used from VS Code (Remote - SSH through Session
# Manager: no open port). Off by default; create it with
#   tofu apply -var train_instance_type=g6e.xlarge -var train_ssh_key="$(cat ~/.ssh/faceblind-train.pub)"
# then: serving/deploy/aws.sh train-ssh (once), train-start, train-stop. Guide: serving/deploy/README.md.
# It shares the GPU quota with the server (4 vCPUs = one GPU machine): stop the server first.

locals {
  train = var.train_instance_type != ""
}

resource "aws_iam_role" "train" {
  count = local.train ? 1 : 0
  name  = "faceblind-va-train"
  assume_role_policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "ec2.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
}

resource "aws_iam_role_policy_attachment" "train_ssm" {
  count      = local.train ? 1 : 0
  role       = aws_iam_role.train[0].name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy" "train" { # read the bucket; write labels and runs under training/
  count = local.train ? 1 : 0
  name  = "faceblind-va-train"
  role  = aws_iam_role.train[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = ["s3:ListBucket"], Resource = aws_s3_bucket.main.arn },
      { Effect = "Allow", Action = ["s3:GetObject"], Resource = "${aws_s3_bucket.main.arn}/*" },
      { Effect = "Allow", Action = ["s3:PutObject", "s3:DeleteObject"], Resource = "${aws_s3_bucket.main.arn}/training/*" },
    ]
  })
}

resource "aws_iam_instance_profile" "train" {
  count = local.train ? 1 : 0
  name  = "faceblind-va-train"
  role  = aws_iam_role.train[0].name
}

resource "aws_security_group" "train" {
  count       = local.train ? 1 : 0
  name        = "faceblind-va-train"
  description = "No way in: VS Code connects through Session Manager"
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "train" {
  count                  = local.train ? 1 : 0
  ami                    = var.train_ami != "" ? var.train_ami : data.aws_ami.gpu.id
  instance_type          = var.train_instance_type
  availability_zone      = var.train_zone != "" ? var.train_zone : null
  iam_instance_profile   = aws_iam_instance_profile.train[0].name
  vpc_security_group_ids = [aws_security_group.train[0].id]

  root_block_device {
    volume_type = "gp3"
    volume_size = var.train_disk_gb # the image (75 GB) + Python packages + labeled pictures + runs
    encrypted   = true
  }

  metadata_options {
    http_tokens = "required"
  }

  user_data = <<-EOT
    #!/bin/bash
    set -e
    install -d -m 700 -o ubuntu -g ubuntu /home/ubuntu/.ssh
    echo "${var.train_ssh_key}" >> /home/ubuntu/.ssh/authorized_keys
    chown ubuntu:ubuntu /home/ubuntu/.ssh/authorized_keys
    chmod 600 /home/ubuntu/.ssh/authorized_keys
    sudo -u ubuntu bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
    echo "export FACEBLIND_BUCKET=${aws_s3_bucket.main.id}" > /etc/profile.d/faceblind.sh
  EOT

  tags = { Name = "faceblind-va-train" }

  lifecycle {
    ignore_changes = [ami, user_data]
  }
}

# Stop it after an idle hour: a forgotten L40S costs about $56 a day. The disk stays (files kept).
resource "aws_cloudwatch_metric_alarm" "train_idle_stop" {
  count               = local.train ? 1 : 0
  alarm_name          = "faceblind-va-train-idle-stop"
  alarm_description   = "Stops the training computer after ${var.idle_stop_minutes} minutes below 5% CPU"
  namespace           = "AWS/EC2"
  metric_name         = "CPUUtilization"
  dimensions          = { InstanceId = aws_instance.train[0].id }
  statistic           = "Average"
  period              = 300
  evaluation_periods  = var.idle_stop_minutes / 5
  threshold           = 5
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = ["arn:aws:automate:${var.region}:ec2:stop"]
}

output "train_instance_id" {
  value = local.train ? aws_instance.train[0].id : ""
}
