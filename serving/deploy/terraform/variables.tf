variable "region" {
  description = "Frankfurt: the closest AWS region to Lebanon"
  type        = string
  default     = "eu-central-1"
}

variable "instance_type" {
  description = "m7i-flex.large: 2 CPUs, 8 GB. g4dn.xlarge: an NVIDIA T4 GPU (needs the GPU quota; switch with -replace=aws_instance.server)"
  type        = string
  default     = "g4dn.xlarge" # GPU quota approved 2026-12-05; m7i-flex.large: the cheaper CPU server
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

variable "train_instance_type" {
  description = "GPU computer for labeling and training (train.tf). \"\": none. g6e.xlarge: NVIDIA L40S 48 GB"
  type        = string
  default     = ""
}

variable "train_ssh_key" {
  description = "Public SSH key VS Code logs in with: the contents of ~/.ssh/faceblind-train.pub"
  type        = string
  default     = ""
}

variable "train_disk_gb" {
  description = "Training computer's disk. Kept while it is stopped (about $0.1 per GB a month)"
  type        = number
  default     = 150
}

variable "train_zone" {
  description = "Zone for the training computer, e.g. eu-central-1a. Another zone helps when AWS has no free GPU (InsufficientInstanceCapacity); changing it replaces the computer"
  type        = string
  default     = ""
}

variable "train_ami" {
  description = "Start the training computer from this image (e.g. a copy of the old one, to keep its files when moving zones). \"\": the plain GPU image"
  type        = string
  default     = ""
}
