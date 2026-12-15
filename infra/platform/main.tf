# Shared by every environment on the cluster: metrics-server (the autoscalers read CPU from it) and the namespace
# that holds the environments' Terraform state. Applied once per cluster, before the environments.
#   export KUBE_CONFIG_PATH=~/.kube/config
#   terraform init && terraform apply
terraform {
  required_version = ">= 1.6"
  required_providers {
    kubernetes = { source = "hashicorp/kubernetes", version = "~> 3.0" }
    helm       = { source = "hashicorp/helm", version = "~> 3.0" }
  }
  backend "kubernetes" {
    secret_suffix  = "churn-platform"
    namespace      = "kube-system"
    config_context = "kind-churn"
  }
}

provider "kubernetes" {
  config_path    = "~/.kube/config"
  config_context = "kind-churn"
}

provider "helm" {
  kubernetes = {
    config_path    = "~/.kube/config"
    config_context = "kind-churn"
  }
}

resource "kubernetes_namespace_v1" "state" {
  metadata { name = "terraform-state" }
}

resource "helm_release" "metrics_server" {
  name       = "metrics-server"
  repository = "https://kubernetes-sigs.github.io/metrics-server/"
  chart      = "metrics-server"
  version    = "3.14.0"
  namespace  = "kube-system"
  # kind's kubelets use self-signed certificates
  set = [{ name = "args", value = "{--kubelet-insecure-tls}" }]
}
