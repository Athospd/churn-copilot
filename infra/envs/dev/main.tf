# The dev environment: the churn-api module with dev's sizes. Its state is a Secret in the cluster (kubernetes backend).
#   export KUBE_CONFIG_PATH=~/.kube/config
#   terraform init && terraform apply
terraform {
  required_version = ">= 1.6"
  required_providers {
    kubernetes = { source = "hashicorp/kubernetes", version = "~> 3.0" }
  }
  backend "kubernetes" {
    secret_suffix  = "churn-dev"
    namespace      = "terraform-state"
    config_context = "kind-churn"
  }
}

provider "kubernetes" {
  config_path    = "~/.kube/config"
  config_context = "kind-churn" # never apply to another cluster by accident
}

module "churn_api" {
  source         = "../../modules/churn-api"
  namespace      = "churn-dev"
  image          = "churn-api:0.1.0"
  min_replicas   = 1
  max_replicas   = 3
  cpu_request    = "100m"
  memory_request = "256Mi"
  memory_limit   = "512Mi"
}

output "url_in_cluster" {
  value = module.churn_api.url_in_cluster
}
