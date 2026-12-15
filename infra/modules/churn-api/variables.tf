variable "namespace" { type = string }
variable "image" { type = string }
variable "min_replicas" { type = number }
variable "max_replicas" { type = number }
variable "cpu_request" { type = string }
variable "memory_request" { type = string }
variable "memory_limit" { type = string }
