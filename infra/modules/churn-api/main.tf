# The churn API in one namespace: the same objects as k8s/*.yaml, with the sizes as variables.
terraform {
  required_providers {
    kubernetes = { source = "hashicorp/kubernetes" }
  }
}

resource "kubernetes_namespace_v1" "this" {
  metadata { name = var.namespace }
}

resource "kubernetes_config_map_v1" "api" {
  metadata {
    name      = "churn-api"
    namespace = kubernetes_namespace_v1.this.metadata[0].name
  }
  data = { ARTIFACTS_DIR = "/app/artifacts" }
}

resource "kubernetes_deployment_v1" "api" {
  metadata {
    name      = "churn-api"
    namespace = kubernetes_namespace_v1.this.metadata[0].name
    labels    = { app = "churn-api" }
  }
  spec {
    replicas = var.min_replicas
    selector { match_labels = { app = "churn-api" } }
    strategy {
      type = "RollingUpdate"
      rolling_update {
        max_surge       = "1"
        max_unavailable = "0"
      }
    }
    template {
      metadata { labels = { app = "churn-api" } }
      spec {
        container {
          name  = "api"
          image = var.image
          port { container_port = 8000 }
          env_from {
            config_map_ref { name = kubernetes_config_map_v1.api.metadata[0].name }
          }
          resources {
            requests = { cpu = var.cpu_request, memory = var.memory_request }
            limits   = { memory = var.memory_limit }
          }
          readiness_probe {
            http_get {
              path = "/ready"
              port = 8000
            }
            period_seconds = 5
          }
          liveness_probe {
            http_get {
              path = "/healthz"
              port = 8000
            }
            initial_delay_seconds = 10
            period_seconds        = 10
          }
        }
      }
    }
  }
  timeouts {
    create = "3m"
    update = "3m"
  }
  lifecycle {
    ignore_changes = [spec[0].replicas] # the autoscaler owns the replica count after the first apply
  }
}

resource "kubernetes_service_v1" "api" {
  metadata {
    name      = "churn-api"
    namespace = kubernetes_namespace_v1.this.metadata[0].name
  }
  spec {
    selector = { app = "churn-api" }
    port {
      port        = 80
      target_port = 8000
    }
  }
}

resource "kubernetes_horizontal_pod_autoscaler_v2" "api" {
  metadata {
    name      = "churn-api"
    namespace = kubernetes_namespace_v1.this.metadata[0].name
  }
  spec {
    min_replicas = var.min_replicas
    max_replicas = var.max_replicas
    scale_target_ref {
      api_version = "apps/v1"
      kind        = "Deployment"
      name        = kubernetes_deployment_v1.api.metadata[0].name
    }
    metric {
      type = "Resource"
      resource {
        name = "cpu"
        target {
          type                = "Utilization"
          average_utilization = 60
        }
      }
    }
  }
}
