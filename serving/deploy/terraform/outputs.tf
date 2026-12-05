output "url" {
  value = "https://${local.domain}"
}

output "dashboard_user" {
  value = var.dashboard_user
}

output "dashboard_password" {
  value     = random_password.dashboard.result
  sensitive = true # see it with: tofu output -raw dashboard_password
}

output "bucket" {
  value = aws_s3_bucket.main.id
}

output "instance_id" {
  value = aws_instance.server.id
}

output "region" {
  value = var.region
}
