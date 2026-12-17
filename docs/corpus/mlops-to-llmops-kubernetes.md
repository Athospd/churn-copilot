---
title: "From MLOps to LLMOps, part 1: Kubernetes, from a Databricks person's view"
description: "I took the churn model off Databricks, put it in a container and ran it on a local Kubernetes cluster. Then I broke it three ways and let it autoscale. Real kubectl output, and the Databricks twin of each piece."
date: 2026-12-15
author: "Athos Damiani"
categories: ["mlops", "kubernetes", "llm"]
image: thumbnail.png
---

![](thumbnail.png)

In [part 0](../2026-12-15-mlops-to-llmops-twins/) I listed what an MLOps engineer already knows about LLMOps, and what's missing. The first gap on the platform side is Kubernetes. On Databricks I never needed it: Model Serving starts the containers, routes the requests, restarts what dies and scales to zero. Most of the places an LLM feature gets deployed run on Kubernetes, though, and when something breaks there, the error messages are in its vocabulary.

So I took the churn model from [the Databricks pipeline](../2026-12-15-mlops-on-databricks/), packaged it as a plain service and ran it on a local cluster. Then I broke it on purpose, three ways, and let it autoscale under load. Everything below is real output from that run. The code is on GitHub: [Athospd/churn-copilot](https://github.com/Athospd/churn-copilot). This repo is where the whole series gets built.

## The twins

Each Kubernetes object has a twin in what Databricks did for me:

| On Databricks | On Kubernetes | What it does |
|---|---|---|
| The served entity: model version, workload size | **Deployment** | How many copies of which image to run, and how to replace them |
| One serving replica | **Pod** | One running copy of the container |
| The endpoint URL | **Service** | One stable name in front of whichever pods are ready |
| Job parameters, the catalog variable | **ConfigMap** (and Secret) | Settings outside the image |
| The `load_test` task that gates a deploy | **Readiness and liveness probes** | Is this pod ready for traffic? Is it still alive? |
| Workload size, scale to zero | **Requests, limits, HorizontalPodAutoscaler** | How much CPU and memory a pod gets, and how many pods to run |
| Moving `@champion` back | **`kubectl rollout undo`** | Going back to the previous version |

![](k8s_objects.png){fig-alt="Diagram of the Kubernetes objects in churn-copilot/k8s. A HorizontalPodAutoscaler (2 to 6 pods, aims at 60% of the CPU request) scales a Deployment (2 replicas of churn-api:0.1.0, rolling update with 1 extra pod and 0 missing). The Deployment runs pods with uvicorn on port 8000, 100m CPU and 256Mi requested, 512Mi maximum. A ConfigMap gives the pods ARTIFACTS_DIR. Probes check /ready and /healthz. A Service, churn-api on port 80, sends a caller's GET /predict/12399 to any ready pod, which answers p_churn 0.3896."}

## The service

Kubernetes runs containers, so first the model needs to be one.

`train/export.py` rebuilds the churn features from the same daily files with DuckDB instead of Spark, using the SQL from the Databricks repo. It trains LightGBM with the default settings on the same time split, and exports three files: the model, the features of the latest snapshot (one row per customer, standing in for the online store) and a small `meta.json`:

```json
{
  "snapshot_date": "2011-09-01",
  "n_train": 47343,
  "n_valid": 12996,
  "valid_auc": 0.7983,
  "valid_auc_recency": 0.7443,
  "n_customers_served": 4335
}
```

The row counts match the Databricks run exactly. The validation AUC is 0.798, against 0.797 for LightGBM with default settings on Databricks: same data, same split, a different LightGBM build.

`api/app.py` is a small FastAPI app with three routes. `/predict/{customer_id}` looks up the customer's features and returns the probability. The other two exist for Kubernetes:

```python
@app.get("/healthz")  # liveness: the process answers
def healthz():
    return {"ok": True}


@app.get("/ready")  # readiness: the model and the features are loaded
def ready():
    ...
```

The Dockerfile has two stages. The first uses `uv` to build the virtual environment from the lock file (`uv sync --locked`), so the image gets exactly the versions I tested. The second copies only that environment, the code and the artifacts into `python:3.12-slim`, and runs as a non-root user. I kept a naive one-stage version (`python:3.12`, `pip install`) to compare:

| Image | Download size | On disk |
|---|---|---|
| naive: `python:3.12` + pip | 719 MB | 2.61 GB |
| two stages, slim, `uv` | 206 MB | 883 MB |

One thing the slim image lacks: LightGBM needs the OpenMP runtime (`libgomp1`), which the full image has and the slim one doesn't, so the Dockerfile installs it.

## The cluster

[kind](https://kind.sigs.k8s.io/) runs a Kubernetes cluster inside Docker, on a laptop. Version 0.33.0 created a one-node cluster running Kubernetes 1.37.0. An image built locally has to be copied into the cluster, because the node doesn't see the laptop's Docker images:

```
$ kind create cluster --name churn
$ kind load docker-image churn-api:0.1.0 --name churn
```

The Deployment is the core of it:

```yaml
spec:
  replicas: 2
  strategy:
    type: RollingUpdate
    rollingUpdate: {maxSurge: 1, maxUnavailable: 0}   # never fewer ready pods than replicas during an update
  template:
    spec:
      containers:
        - name: api
          image: churn-api:0.1.0
          resources:
            requests: {cpu: 100m, memory: 256Mi}
            limits: {memory: 512Mi}
          readinessProbe:        # traffic only once the model and features are loaded
            httpGet: {path: /ready, port: 8000}
            periodSeconds: 5
          livenessProbe:         # restart the container if the process stops answering
            httpGet: {path: /healthz, port: 8000}
            initialDelaySeconds: 10
            periodSeconds: 10
```

What each part does:

- **`replicas: 2`**: Kubernetes keeps two pods running. It doesn't run them once; it keeps checking, and starts a new pod whenever the count drops.
- **Requests and limits**: the request is what the scheduler reserves for the pod (a tenth of a CPU, 256 MiB). The limit is the most memory it may use before the kernel kills it. I set no CPU limit: a pod over its CPU share gets slowed down, not killed, and the autoscaler below needs to see that extra demand.
- **Two probes, two questions**: readiness decides whether the Service sends the pod traffic; liveness decides whether to restart it. A pod that is loading its model is alive but not ready.
- **`maxUnavailable: 0`**: during an update, a new pod has to be ready before an old one goes away.

```
$ kubectl apply -f k8s/configmap.yaml -f k8s/deployment.yaml -f k8s/service.yaml
configmap/churn-api created
deployment.apps/churn-api created
service/churn-api created
$ kubectl rollout status deployment/churn-api --timeout=180s
Waiting for deployment "churn-api" rollout to finish: 0 of 2 updated replicas are available...
Waiting for deployment "churn-api" rollout to finish: 1 of 2 updated replicas are available...
deployment "churn-api" successfully rolled out
```

The Service gives the pods one name, `churn-api`, inside the cluster. Twenty requests from a throwaway pod, counted by which pod answered:

```
$ kubectl logs curl | head -3
{"customer_id":12399,"snapshot_date":"2011-09-01","p_churn":0.3896,"pod":"churn-api-598d6f5fd8-ht552"}
{"customer_id":12399,"snapshot_date":"2011-09-01","p_churn":0.3896,"pod":"churn-api-598d6f5fd8-ht552"}
{"customer_id":12399,"snapshot_date":"2011-09-01","p_churn":0.3896,"pod":"churn-api-598d6f5fd8-jkcnk"}
$ kubectl logs curl | grep -o '"pod":"[^"]*' | cut -d'"' -f4 | sort | uniq -c
     11 churn-api-598d6f5fd8-ht552
      9 churn-api-598d6f5fd8-jkcnk
```

Customer 12399, the one I followed through the Databricks post, has a churn probability of 0.39 at the 2011-09-01 snapshot.

## Break it, three ways

**1. Kill a pod.** I deleted one of the two:

```
$ kubectl delete pod churn-api-598d6f5fd8-ht552 --wait=false
pod "churn-api-598d6f5fd8-ht552" deleted from default namespace
$ kubectl get pods -l app=churn-api
NAME                         READY   STATUS              RESTARTS   AGE
churn-api-598d6f5fd8-ht552   1/1     Terminating         0          35s
churn-api-598d6f5fd8-jkcnk   1/1     Running             0          35s
churn-api-598d6f5fd8-t48k6   0/1     ContainerCreating   0          0s
```

The replacement was created in the same second, and it was ready within six seconds. Nobody restarted anything: the Deployment asked for two pods, saw one, and made another. This is the idea under all of Kubernetes. You declare the state you want, and controllers keep moving the cluster towards it. A Databricks Asset Bundle declares jobs the same way, but only at deploy time; here it's checked all the time.

**2. Deploy an image that doesn't exist.** I asked for version `0.2.0`, which I never built:

```
$ kubectl set image deployment/churn-api api=churn-api:0.2.0
deployment.apps/churn-api image updated
$ kubectl rollout status deployment/churn-api --timeout=45s
Waiting for deployment "churn-api" rollout to finish: 1 out of 2 new replicas have been updated...
error: timed out waiting for the condition
$ kubectl get pods -l app=churn-api
NAME                         READY   STATUS             RESTARTS   AGE
churn-api-598d6f5fd8-jkcnk   1/1     Running            0          94s
churn-api-598d6f5fd8-t48k6   1/1     Running            0          59s
churn-api-64d78bcbff-xtd6l   0/1     ImagePullBackOff   0          45s
```

The new pod can't pull its image, so it never becomes ready. Because of `maxUnavailable: 0`, the two old pods were never touched, and the API kept answering during the failed rollout:

```
$ kubectl run curl --restart=Never --image=curlimages/curl:8.17.0 -- sh -c 'curl -s churn-api/predict/12399'; kubectl logs curl
{"customer_id":12399,"snapshot_date":"2011-09-01","p_churn":0.3896,"pod":"churn-api-598d6f5fd8-jkcnk"}
```

Going back is one command:

```
$ kubectl rollout undo deployment/churn-api
Warning: resource deployments/churn-api was previously managed with 'kubectl apply'. Rolling back will not update the kubectl.kubernetes.io/last-applied-configuration annotation, which may cause unexpected behavior on future 'kubectl apply' operations. Consider using 'kubectl apply' with your previous configuration file instead.
deployment.apps/churn-api rolled back
$ kubectl rollout status deployment/churn-api --timeout=120s
deployment "churn-api" successfully rolled out
```

The warning is worth reading. `rollout undo` fixes the cluster but not the YAML file, so the next `kubectl apply` would bring the bad version back. It's the same as on Databricks: moving `@champion` back by hand works, but the fix that lasts goes through git and CI. When the manifests live in the repo, the rollback is a revert commit.

**3. Set the memory limit too low.** I gave the pods 100 MiB:

```
$ kubectl set resources deployment/churn-api -c api --limits=memory=100Mi --requests=memory=100Mi
deployment.apps/churn-api resource requirements updated
$ kubectl get pods -l app=churn-api
NAME                         READY   STATUS    RESTARTS     AGE
churn-api-598d6f5fd8-jkcnk   1/1     Running   0            112s
churn-api-598d6f5fd8-t48k6   1/1     Running   0            77s
churn-api-74b4c77b64-zk95x   0/1     Running   1 (2s ago)   3s
$ kubectl describe pod churn-api-74b4c77b64-zk95x | grep -A4 'Last State'
Last State:     Terminated
Reason:       OOMKilled
Exit Code:    137
```

The new pod was killed one second after it started, while loading the model and the features, and Kubernetes kept restarting it. The rollout didn't pass this pod, so the old ones kept serving again, and `rollout undo` put the right limit back. How much does the pod actually use? With metrics-server installed:

```
$ kubectl top pods -l app=churn-api
NAME                         CPU(cores)   MEMORY(bytes)
churn-api-598d6f5fd8-jkcnk   2m           113Mi
churn-api-598d6f5fd8-t48k6   2m           114Mi
```

About 113 MiB at rest, so 100 MiB could never work. Setting requests and limits from a measurement, not a guess, is the habit to take from this. An LLM serving pod has the same problem at a larger scale: the model's weights set the floor for memory.

## Autoscaling

The HorizontalPodAutoscaler adds pods when the average CPU use is above 60% of the request, between 2 and 6 pods:

```yaml
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: churn-api}
  minReplicas: 2
  maxReplicas: 6
  metrics:
    - type: Resource
      resource: {name: cpu, target: {type: Utilization, averageUtilization: 60}}
```

It reads CPU from metrics-server, which kind doesn't install. On kind it also needs `--kubelet-insecure-tls`, because the node's certificates are self-signed; the README has the two commands. For load, I started four pods that call the API in a loop:

```
$ kubectl create deployment load --image=curlimages/curl:8.17.0 --replicas=4 -- sh -c 'while true; do curl -s -o /dev/null churn-api/predict/12399; done'
$ kubectl get hpa churn-api --watch
NAME        REFERENCE              TARGETS       MINPODS   MAXPODS   REPLICAS   AGE
churn-api   Deployment/churn-api   cpu: 2%/60%   2         6         2          9s
churn-api   Deployment/churn-api   cpu: 338%/60%   2         6         2          15s
churn-api   Deployment/churn-api   cpu: 759%/60%   2         6         4          30s
churn-api   Deployment/churn-api   cpu: 471%/60%   2         6         6          45s
churn-api   Deployment/churn-api   cpu: 318%/60%   2         6         6          60s
churn-api   Deployment/churn-api   cpu: 305%/60%   2         6         6          75s
churn-api   Deployment/churn-api   cpu: 301%/60%   2         6         6          90s
...
```

From 2 to 6 pods within 40 seconds of the load starting. CPU stays at 300% of the request even with 6 pods, because 6 is the maximum I set and all the pods share one laptop: the numbers show the mechanism, not a capacity plan. Two things to notice:

- The percentage is relative to the **request** (100m). A request that is too small makes every pod look overloaded; one that is too large never triggers a scale-up. Requests drive both scheduling and scaling.
- CPU is a stand-in for load. For a model API it's a reasonable one. For an LLM server it's a poor one: the work happens on a GPU, and how busy the GPU looks says little about how many requests are waiting. LLM servers are usually scaled on queue length or requests in flight, through custom metrics.

Then I deleted the load. CPU fell to 2% within half a minute, but the pods stayed:

```
$ kubectl delete deployment load
deployment.apps "load" deleted from default namespace
$ kubectl get hpa churn-api --watch
NAME        REFERENCE              TARGETS         MINPODS   MAXPODS   REPLICAS   AGE
churn-api   Deployment/churn-api   cpu: 251%/60%   2         6         6          5m1s
churn-api   Deployment/churn-api   cpu: 33%/60%    2         6         6          5m16s
churn-api   Deployment/churn-api   cpu: 2%/60%     2         6         6          5m31s
churn-api   Deployment/churn-api   cpu: 2%/60%     2         6         6          10m
churn-api   Deployment/churn-api   cpu: 2%/60%     2         6         4          10m
churn-api   Deployment/churn-api   cpu: 3%/60%     2         6         2          10m
```

The HPA waited about five minutes before removing pods, then went from 6 to 2. That wait is on purpose: by default, Kubernetes scales down using the highest recommendation of the last five minutes, so a short lull doesn't throw away pods that the next burst needs. Scaling up has no such wait.

On Databricks, "scale to zero" and the workload size are two settings on the endpoint. Here they are a Deployment, an autoscaler, a metrics server and a request size, each of which can be wrong on its own. That's the price of the control.

## What I can answer now

- **What happens during a rolling update?** New pods start next to the old ones, as `maxSurge` allows. An old pod is removed only when a new one passes its readiness probe, as `maxUnavailable` allows. A bad version stalls the rollout without taking the service down, and `rollout undo` goes back to the previous ReplicaSet.
- **Liveness or readiness?** Readiness controls traffic; liveness controls restarts. A model that takes a while to load needs readiness, or the first requests hit a pod with no model.
- **Requests or limits?** Requests are reserved and drive scheduling and autoscaling. Limits are a ceiling; going over the memory limit gets the container killed (`OOMKilled`, exit code 137). Set both from measured use.
- **How do you autoscale an inference service?** With an HPA on a metric that tracks load. CPU works for a small model like this one. For LLMs, queue depth or requests in flight.

Next in the series: [Terraform, the bundle for everything else](../2026-12-15-mlops-to-llmops-terraform/).
