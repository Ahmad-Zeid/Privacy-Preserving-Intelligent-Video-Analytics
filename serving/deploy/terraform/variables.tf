variable "region" {
  description = "Frankfurt: the closest AWS region to Lebanon"
  type        = string
  default     = "eu-central-1"
}

variable "instance_type" {
  description = "m7i-flex.large: 2 CPUs, 8 GB, free-plan eligible. A GPU type (g4dn.xlarge) needs a paid plan and a quota increase, plus a GPU image"
  type        = string
  default     = "m7i-flex.large"
}

variable "disk_gb" {
  description = "System disk: Docker images, cached model weights and job results"
  type        = number
  default     = 40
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
