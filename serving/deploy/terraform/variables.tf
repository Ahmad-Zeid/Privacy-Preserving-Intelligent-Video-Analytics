variable "region" {
  description = "Frankfurt: the closest AWS region to Lebanon"
  type        = string
  default     = "eu-central-1"
}

variable "instance_type" {
  description = "m7i-flex.large: 2 CPUs, 8 GB. g4dn.xlarge: an NVIDIA T4 GPU (needs the GPU quota; switch with -replace=aws_instance.server)"
  type        = string
  default     = "m7i-flex.large"
}

variable "disk_gb" {
  description = "System disk: Docker images, cached model weights and job results (the GPU image needs more)"
  type        = number
  default     = 60
}

variable "allowed_cidrs" {
  description = "Who may open the dashboard (on top of the password). Narrow it to an office's addresses if you can"
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "dashboard_user" {
  type    = string
  default = "airbus"
}

variable "idle_stop_minutes" {
  description = "Stop the server after this long without work (multiple of 5)"
  type        = number
  default     = 60
}
