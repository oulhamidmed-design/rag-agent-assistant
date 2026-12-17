# Déploiement sur Google Kubernetes Engine (GKE)

## Architecture dans le cluster

```
                 réseau de l'entreprise (VPN)
                            │
                Ingress interne (gce-internal)
                            │
                 Service rag-api (ClusterIP)
                            │
        Deployment rag-api : 2 à 6 pods (HPA sur le CPU)
              │                              │
   Service chroma :8000              Service ollama :11434
   StatefulSet + disque 5 Go         StatefulSet + GPU L4 + disque 30 Go (modèles)
```

* **API sans état** : plusieurs réplicas derrière le Service ; l'autoscaler (HPA) ajoute des pods au-dessus de 70 % de CPU.
* **Chroma en mode serveur** : tous les pods de l'API partagent la même base vectorielle (en local, Chroma est un simple dossier).
* **Ollama sur un nœud GPU** : le modèle Llama et le modèle d'embeddings tournent dans le cluster, aucune donnée ne sort vers un fournisseur d'IA externe.
* **Ingress interne** : l'assistant n'est pas exposé sur Internet.
* **Jobs** : `pull-models` télécharge les modèles, `ingest-docs` indexe les documents.

## Commandes

```bash
PROJECT_ID=mon-projet
REGION=europe-west9          # Paris

# 1. Cluster Autopilot et registre d'images
gcloud container clusters create-auto rag-cluster --region $REGION --project $PROJECT_ID
gcloud artifacts repositories create rag --repository-format docker --location $REGION

# 2. Image de l'API
gcloud auth configure-docker $REGION-docker.pkg.dev
docker build -t $REGION-docker.pkg.dev/$PROJECT_ID/rag/rag-api:v1 .
docker push $REGION-docker.pkg.dev/$PROJECT_ID/rag/rag-api:v1

# 3. Déploiement
gcloud container clusters get-credentials rag-cluster --region $REGION
cd k8s && kustomize edit set image rag-api=$REGION-docker.pkg.dev/$PROJECT_ID/rag/rag-api:v1
kubectl apply -k .
kubectl -n rag-assistant create secret generic rag-api-secrets --from-literal=LANGSMITH_API_KEY=lsv2_...
kubectl -n rag-assistant get pods -w

# 4. Test depuis le cluster
kubectl -n rag-assistant port-forward svc/rag-api 8000:80
curl -X POST localhost:8000/chat -H 'content-type: application/json' -d '{"question":"Combien de jours de télétravail ?"}'
```

Le workflow GitHub Actions `deploy-gke.yml` fait les étapes 2 et 3 automatiquement (authentification par Workload Identity Federation, sans clé de compte de service stockée dans GitHub).

## Coûts et alternative sans GPU

Un nœud GPU L4 coûte environ 0,70 €/h sur GKE Autopilot. Pour une démo, supprimez le `nodeSelector` GPU d'`ollama.yaml` : Llama 3.2 3B tourne sur CPU (4 vCPU, 16 Go), plus lentement (environ 5 à 10 mots par seconde).
