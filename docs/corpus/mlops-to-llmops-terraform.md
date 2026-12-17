---
title: "From MLOps to LLMOps, part 2: Terraform, the bundle for everything else"
description: "The Kubernetes objects from part 1, rewritten in Terraform: one module, a dev and a prod environment, state with locking, drift caught and fixed, and the one place where Terraform and the autoscaler fight. Real output from a local run."
date: 2026-12-15
author: "Athos Damiani"
categories: ["mlops", "terraform", "kubernetes", "llm"]
image: thumbnail.png
---

![](thumbnail.png)

In [part 1](../2026-12-15-mlops-to-llmops-kubernetes/) I deployed the churn API to a local Kubernetes cluster with `kubectl apply` and a folder of YAML. That works for one environment and one person. It doesn't say what dev and prod should differ in, it doesn't notice when someone changes the cluster by hand, and nothing stops two people from deploying at once. On Databricks, a bundle handled all three for me. Outside Databricks, the usual tool is Terraform.

This post rewrites part 1's objects in Terraform and runs them against the same kind cluster: one module, two environments, state with locking, a manual change caught and undone, and a teardown. Everything runs locally and costs nothing. The AWS version (network, database, a managed cluster) comes later in the series, on top of the same ideas. The code is in [Athospd/churn-copilot](https://github.com/Athospd/churn-copilot), in `infra/`.

## The twin I was already using

The churn pipeline's [`databricks.yml`](https://github.com/Athospd/churn-mlops-databricks/blob/main/databricks.yml) declares two jobs and three targets (dev, staging, prod), and `databricks bundle deploy -t prod` makes the workspace match the file. That is Terraform's model, and not by accident. The Databricks docs say it directly: bundles were ["originally built on top of the Databricks Terraform provider"](https://docs.databricks.com/aws/en/dev-tools/bundles/direct). Newer CLI versions replaced Terraform with their own deployment engine, but kept the idea. The bundle state that my last `bundle deploy` left on disk, `.databricks/bundle/dev/resources.json`, starts with the same bookkeeping fields a Terraform state has:

```json
{"state_version": 3, "cli_version": "1.30.0", "lineage": "0e91bbbf-...", "serial": 5, "state": {"resources.jobs.churn_daily": ...
```

So the concepts carry over almost one to one:

| Databricks bundle | Terraform | What it does |
|---|---|---|
| `databricks.yml` | `.tf` files | The resources you want, as code |
| `targets: dev, staging, prod` | One root folder per environment, calling a shared module | Same project, different sizes and names |
| `${var.catalog}` | Module variables | What differs between environments |
| `bundle validate` | `terraform validate`, `terraform plan` | Check the code, then preview the changes |
| `bundle deploy` | `terraform apply` | Make the real thing match the code |
| `bundle destroy` | `terraform destroy` | Remove everything the code created |
| The state the CLI keeps in the workspace | The Terraform state, plus a lock | What was deployed last time |

## The layout

![](tf_layout.png){fig-alt="Diagram of churn-copilot/infra. Three roots: infra/platform (metrics-server through Helm, the terraform-state namespace, applied once per cluster), infra/envs/dev (the churn-api module, 1 to 3 pods) and infra/envs/prod (the churn-api module, 2 to 6 pods). Both environments call infra/modules/churn-api: namespace, ConfigMap, Deployment that ignores replicas, Service and HPA, with the sizes as variables. In the kind cluster, each root gets its namespace and its state, stored as a Secret with a Lease for the lock."}

- **`infra/modules/churn-api/`**: part 1's five objects (namespace, ConfigMap, Deployment, Service, autoscaler), with the sizes as variables. Nothing in it knows about dev or prod.
- **`infra/envs/dev/` and `infra/envs/prod/`**: a few lines each. They call the module with their own namespace and sizes, and each has its own state, so a mistake in dev can't touch prod's state.
- **`infra/platform/`**: what every environment on the cluster shares: metrics-server, which the autoscalers need, installed from its Helm chart, and the namespace where the environments keep their state. Part 1 installed metrics-server with `kubectl apply` and patched in a flag by hand; here the flag is one line of the code.

The prod root, whole:

```hcl
terraform {
  required_version = ">= 1.6"
  required_providers {
    kubernetes = { source = "hashicorp/kubernetes", version = "~> 3.0" }
  }
  backend "kubernetes" {
    secret_suffix  = "churn-prod"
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
  namespace      = "churn-prod"
  image          = "churn-api:0.1.0"
  min_replicas   = 2
  max_replicas   = 6
  cpu_request    = "100m"
  memory_request = "256Mi"
  memory_limit   = "512Mi"
}
```

Dev is the same file with `churn-dev` and 1 to 3 pods. The details that matter:

- **`config_context = "kind-churn"`**, in both the backend and the provider. Without it, Terraform uses whatever cluster `kubectl` points to at that moment, and that is how a dev apply lands in prod.
- **The provider version is pinned** (`~> 3.0`), and `terraform init` writes the exact version and checksums to `.terraform.lock.hcl`, which goes in git. It's the `uv.lock` of infrastructure. This run used Terraform 1.17.3, the kubernetes provider 3.6.0 and the helm provider 3.3.0.
- **The state lives in the cluster.** The `kubernetes` backend stores each root's state in a Secret and locks it with a Lease. It's free and it locks, which is enough for this post. It also dies with the cluster, so a real setup keeps state somewhere else (an S3 bucket, for the AWS post).

## Plan, then apply

```
$ terraform plan -no-color -out=plan.bin
...
Plan: 5 to add, 0 to change, 0 to destroy.

Changes to Outputs:
  + url_in_cluster = "http://churn-api.churn-dev.svc.cluster.local"

Saved the plan to: plan.bin
$ terraform apply -no-color plan.bin
...
Apply complete! Resources: 5 added, 0 changed, 0 destroyed.
$ kubectl get secrets -n terraform-state
NAME                        TYPE     DATA   AGE
tfstate-default-churn-dev   Opaque   1      12s
```

Saving the plan to a file and applying that file means what gets applied is exactly what was reviewed, even if the code or the cluster changes in between. The bundle CLI added the same thing recently (`bundle plan`, then `bundle deploy --plan`).

A second `terraform plan` right away is the check that the code and the cluster agree:

```
No changes. Your infrastructure matches the configuration.
```

## Drift: someone changes the cluster by hand

Say a teammate fixes a memory problem at 2 a.m. with kubectl, and doesn't tell anyone:

```
$ kubectl set resources deployment/churn-api -n churn-dev -c api --limits=memory=1Gi
deployment.apps/churn-api resource requirements updated
```

The next plan finds it, and proposes to put the code's value back:

```
$ terraform plan -no-color
...
  # module.churn_api.kubernetes_deployment_v1.api will be updated in-place
  ~ resource "kubernetes_deployment_v1" "api" {
...
                      ~ resources {
                          ~ limits   = {
                              ~ "memory" = "1Gi" -> "512Mi"
                            }
...
Plan: 0 to add, 1 to change, 0 to destroy.
```

This is drift in the infrastructure sense: the real thing no longer matches the code. It's a different problem from data drift, with a similar cure: detect it on a schedule (a nightly `terraform plan` that alerts when it isn't empty), then decide. Either the code was right, and `apply` reverts the change, or the teammate was right, and the fix goes into the code through a pull request. Here I applied, and the limit went back to 512Mi.

`terraform plan -refresh-only` shows only what changed outside Terraform, without proposing anything. On this provider it also lists harmless noise: empty `annotations = {}` and `labels = {}` maps on every object, and a new `resource_version` on the autoscaler, which Kubernetes bumps on every status update. Reading a plan means learning which lines matter.

## Where Terraform and the autoscaler fight

Under load, the autoscaler did its job and scaled dev to 3 pods. Then I ran a plan:

```
$ kubectl get hpa churn-api -n churn-dev
NAME        REFERENCE              TARGETS          MINPODS   MAXPODS   REPLICAS   AGE
churn-api   Deployment/churn-api   cpu: 1035%/60%   1         3         3          91s
$ terraform plan -no-color
...
  # module.churn_api.kubernetes_deployment_v1.api will be updated in-place
  ~ resource "kubernetes_deployment_v1" "api" {
        id               = "churn-dev/churn-api"
        # (1 unchanged attribute hidden)

      ~ spec {
          ~ replicas                  = "3" -> "1"
...
Plan: 0 to add, 1 to change, 0 to destroy.
```

The code says 1 replica; the autoscaler says 3. An apply at that moment would cut the pods to one in the middle of the load, and the autoscaler would then scale it back up. Two controllers own the same field, and the fix is to give it to one of them:

```hcl
  lifecycle {
    ignore_changes = [spec[0].replicas] # the autoscaler owns the replica count after the first apply
  }
```

Terraform sets the replica count when it creates the Deployment, and never again. With the load still running:

```
$ terraform plan -no-color
...
No changes. Your infrastructure matches the configuration.
```

The same question comes up with anything that changes itself at run time: autoscalers, operators, a model alias that a promotion gate moves. On Databricks, the bundle deploys the serving endpoint's definition, but the `champion` alias is moved by `validate.py`, not by the bundle. Deciding which tool owns which field is part of the design.

## Two people, one state

The state is the record of what exists. If two applies wrote it at once, it would end up wrong. So Terraform takes a lock first. In one terminal, I started an apply and left it at the "yes" prompt; in another, I ran a plan:

```
$ terraform plan -no-color

Error: Error acquiring the state lock

Error message: the state is already locked by another terraform client
Lock Info:
  ID:        0218bd06-f1a7-1c11-8987-ace2adce2186
  Path:
  Operation: OperationTypeApply
  Who:       ATHOS\ap_da@athos
  Version:   1.17.3
  Created:   2026-12-15 19:38:51.2686514 +0000 UTC
  Info:
$ kubectl get leases -n terraform-state
NAME                             HOLDER                                 AGE
lock-tfstate-default-churn-dev   0218bd06-f1a7-1c11-8987-ace2adce2186   2m7s
```

The error names who holds the lock and since when. When the first apply ended, the Lease's holder went back to empty, and the state was free again. In CI, this does the same job as the churn repo's `concurrency` setting in GitHub Actions, one level lower: even two different pipelines can't write the same state at once.

## Prod, from the same module

```
$ terraform apply -auto-approve -no-color
...
Apply complete! Resources: 5 added, 0 changed, 0 destroyed.
$ kubectl get deploy,hpa -n churn-prod
NAME                        READY   UP-TO-DATE   AVAILABLE   AGE
deployment.apps/churn-api   2/2     2            2           8s

NAME                                            REFERENCE              TARGETS              MINPODS   MAXPODS   REPLICAS   AGE
horizontalpodautoscaler.autoscaling/churn-api   Deployment/churn-api   cpu: <unknown>/60%   2         6         2          1s
$ kubectl get secrets -n terraform-state
NAME                         TYPE     DATA   AGE
tfstate-default-churn-dev    Opaque   1      7m35s
tfstate-default-churn-prod   Opaque   1      11s
```

Two environments, two states, one module. Both answer for customer 12399:

```
$ kubectl logs curl
{"customer_id":12399,"snapshot_date":"2011-09-01","p_churn":0.3896,"pod":"churn-api-6bc7bb84c4-zvvcd"}
{"customer_id":12399,"snapshot_date":"2011-09-01","p_churn":0.3896,"pod":"churn-api-6bc7bb84c4-bzdcb"}
```

## Destroy

```
$ terraform destroy -auto-approve -no-color
...
Plan: 0 to add, 0 to change, 5 to destroy.
...
module.churn_api.kubernetes_namespace_v1.this: Destruction complete after 7s
Destroy complete! Resources: 5 destroyed.
```

Destroy removes exactly what the state lists, in the reverse order of the dependencies, and nothing else: the prod namespace stayed. On a laptop it saves memory. On a cloud account it's the habit that keeps a weekend experiment from becoming a monthly bill, and the reason the AWS post will end with it too.

## In CI

The repo runs `terraform fmt -check`, `terraform init -backend=false` and `terraform validate` for each of the three roots on every pull request (`.github/workflows/terraform.yml`). It doesn't run `plan` or `apply`. The image needs the model files, which are built from data that isn't in the repo, and the state lives in a cluster on my laptop. Plan-on-PR needs a cluster CI can reach and state CI can read, which is what the AWS post adds.

## What I can answer now

- **How do you manage Terraform state for a team?** Remote, locked and per environment: a backend that several people and CI can reach (here a Kubernetes Secret, on AWS an S3 bucket), a lock so two applies can't overlap, and one state per environment so a mistake stays in its blast radius.
- **How do dev, staging and prod differ in your Terraform?** Only in variables. One module holds the resources; each environment is a small root that calls it with its own names and sizes, the same way bundle targets work.
- **What is drift in IaC?** The real infrastructure no longer matching the code, usually because of a manual change. `terraform plan` shows it; you either apply to revert it or move the change into the code.
- **What should Terraform not own?** Fields that something else changes at run time, like a replica count under an autoscaler. Use `ignore_changes`, or Terraform and the controller will undo each other.

Next in the series: [part 3, one LLM call, measured](../2026-12-17-mlops-to-llmops-llm-basics/): tokens, latency, cost and structured output.
