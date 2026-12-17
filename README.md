# Assistant RAG métier avec agent IA

![CI](https://github.com/oulhamidmed-design/rag-agent-assistant/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/agent-LangGraph-1C3C3C)
![Ollama](https://img.shields.io/badge/LLM-Llama%203.2%20via%20Ollama-black)
![GKE](https://img.shields.io/badge/deploy-Kubernetes%20(GKE)-4285F4)

Un assistant interne qui répond aux questions des employés (télétravail, notes de frais, congés, sécurité, onboarding) **à partir des documents de l'entreprise**, en citant ses sources, et qui dit « je ne sais pas » plutôt que d'inventer.

Le modèle de langage (Llama 3.2) tourne **en local via Ollama** : aucune donnée interne n'est envoyée à un fournisseur d'IA externe.

> Les documents de `data/docs/` décrivent une entreprise **fictive** (Nordline Logistique), créée pour la démonstration.

## Ce que fait le projet

| Brique | Rôle | Techno |
|---|---|---|
| Ingestion | charge les PDF / Markdown, découpe en morceaux, calcule les embeddings, indexe | LangChain, `nomic-embed-text`, Chroma |
| Agent | reformule la question, cherche, **trie les résultats**, recommence si rien n'est pertinent, répond, **vérifie** la réponse | LangGraph |
| Fine-tuning | adapte Llama au style de réponse attendu (français, concis, sources citées) | LoRA / QLoRA, PEFT, transformers |
| API | chat (JSON ou streaming SSE), ingestion de fichiers, santé | FastAPI |
| Observabilité et évaluation | trace chaque étape de l'agent, compare le modèle de base et le modèle fine-tuné | LangSmith |
| Déploiement | image Docker, manifests Kubernetes, CI/CD GitHub Actions vers GKE | Docker, Kubernetes, GKE |

## Architecture de l'agent

```mermaid
flowchart LR
    Q([Question]) --> S[retrieve<br/>top-k dans Chroma]
    R[rewrite<br/>autre formulation] --> S
    S --> G{grade<br/>la phrase qui répond<br/>est-elle dans l'extrait ?}
    G -- oui --> A[generate<br/>réponse + sources]
    G -- non, essais restants --> R
    G -- non, plus d'essai --> N[not_found<br/>réponse honnête]
    A --> V{verify<br/>réponse justifiée ?}
    V -- oui --> F([Réponse])
    V -- refus du modèle --> N
    V -- non, essais restants --> A
    N --> F
```

Pourquoi un agent plutôt qu'une chaîne RAG simple ? Une chaîne « chercher puis répondre » répond même quand la recherche ne ramène rien d'utile, et le modèle comble alors les trous en inventant. Ici :

1. **grade** jette les extraits hors sujet avant la génération : le LLM doit **recopier la phrase de l'extrait qui répond**, et le code vérifie que cette phrase existe vraiment dans l'extrait ;
2. si rien n'est pertinent, **rewrite** essaie une autre formulation (synonymes, termes plus larges). Au premier passage, la question est utilisée telle quelle : elle trouve déjà le bon document dans 100 % des cas du jeu d'évaluation ;
3. **verify** contrôle par des règles (dans `app/agent/grounding.py`) que chaque chiffre de la réponse est dans les extraits avec la même unité (« 2 jours », « 2,50 € ») et que les mots de la réponse s'y retrouvent ; sinon la réponse est régénérée avec une consigne plus stricte ;
4. après le nombre d'essais maximal, l'agent répond qu'il ne sait pas et oriente vers le bon service.

## Démarrage rapide

### Avec Docker Compose (tout compris)

```bash
docker compose up -d --build      # Ollama + téléchargement des modèles + indexation + API
curl -s -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"question": "Combien de jours de télétravail par semaine ?"}' | jq
```

Documentation interactive de l'API : http://localhost:8000/docs

### En local

```bash
make install                      # virtualenv + dépendances
ollama pull llama3.2:3b && ollama pull nomic-embed-text
make ingest                       # indexe data/docs dans Chroma
make run                          # API sur http://localhost:8000
```

### Exemple de réponse

```json
{
  "answer": "Vous pouvez télétravailler jusqu'à 2 jours par semaine, fixés avec votre manager et déclarés dans Nordline People avant le vendredi [politique_teletravail.md].",
  "sources": [{"source": "politique_teletravail.md", "page": null, "excerpt": "Chaque salarié éligible peut télétravailler jusqu'à 2 jours par semaine…"}],
  "query": "nombre de jours de télétravail autorisés par semaine",
  "grounded": true,
  "steps": ["rewrite: Combien de jours de télétravail ?", "retrieve: 4 chunks", "grade: 2/4 relevant", "generate", "verify: grounded"]
}
```

`steps` montre le chemin suivi par l'agent : utile pour comprendre une mauvaise réponse.

## API

| Méthode | Route | Description |
|---|---|---|
| `POST` | `/chat` | `{"question": "..."}` → réponse, sources, requête reformulée, étapes |
| `POST` | `/chat/stream` | même chose en Server-Sent Events : événements `step`, `token` (mot à mot), puis `done` avec les sources |
| `POST` | `/ingest` | upload de fichiers PDF / MD / TXT, indexés immédiatement (ré-indexer un fichier met à jour ses morceaux, sans doublon) |
| `GET` | `/health` | sonde de santé utilisée par Docker et Kubernetes |

## Fine-tuning (LoRA / QLoRA)

Voir [`finetune/README.md`](finetune/README.md). En résumé : 35 paires question/réponse écrites à la main + des paires générées par le LLM puis relues → entraînement QLoRA 4 bits de Llama 3.2 3B sur GPU → fusion de l'adaptateur → conversion GGUF → import dans Ollama sous le nom `nordline-llama`.

Le fine-tuning n'apprend pas les faits (ils viennent du RAG et changent souvent) : il apprend **la forme** des réponses (français, concision, citation des sources, refus quand l'information manque).

## Évaluation (LangSmith)

```bash
make eval MODELS="llama3.2:3b nordline-llama"
```

15 questions (dont une hors sujet) avec la réponse attendue et le document source attendu. Pour chaque modèle :

* `retrieval` : le bon document est-il dans les résultats de la recherche (avant le tri) ?
* `correct` : la réponse contient-elle l'information attendue (contrôle par règles : chiffre et unité) ?
* `grounded` : l'étape de vérification de l'agent a-t-elle validé la réponse ?
* `refusal` : sur la question hors sujet, l'agent refuse-t-il de répondre ?
* `latency` : temps moyen par question

### Résultats mesurés (Llama 3.2 3B via Ollama, sur CPU 8 cœurs, sans GPU)

| retrieval | correct | grounded | refus hors sujet | latence moyenne |
|---|---|---|---|---|
| 100 % | **93 %** (13/14) | 100 % | 100 % | 20 s |

Aucune réponse fausse : la seule question manquée (part de la mutuelle) reçoit un refus honnête. Détail par question : `eval/results/llama3.2_3b.json`.

**Ce que ces mesures ont changé dans le code.** La première version utilisait le LLM comme juge oui/non pour `grade` et `verify`. Testé avec le vrai modèle 3B, il répondait « non » à presque tout (6 questions sur 14 recevaient un refus alors que l'information existait, 57 % de bonnes réponses). Trois formulations ont été comparées sur 60 extraits : « oui/non » gardait 8 bons extraits sur 15, « explique puis conclus » 0 sur 15, « recopie la phrase qui répond » **13 sur 15**. D'où les choix actuels : extraction pour `grade`, règles déterministes pour `verify` et pour l'évaluation.

Avec `LANGSMITH_API_KEY`, chaque exécution est tracée dans LangSmith (une trace par nœud du graphe) et les deux modèles sont comparés comme deux expériences sur le même jeu de données.

## Déploiement sur GKE

Voir [`docs/deploy-gke.md`](docs/deploy-gke.md) : API sans état (2 à 6 pods avec autoscaling), Chroma en mode serveur, Ollama sur un nœud GPU, Ingress interne (non exposé sur Internet), workflow GitHub Actions avec Workload Identity Federation.

## Qualité

* **Tests** : `make test` — 16 tests (ingestion, chaque chemin du graphe, règles de vérification, API, streaming) avec un **faux LLM scripté** : ils tournent en 1 seconde, sans Ollama ni GPU.
* **CI** : lint (ruff), tests, validation des manifests Kubernetes (kubeconform), build de l'image Docker.
* **Image** : build multi-étapes, utilisateur non-root, healthcheck.

## Structure

```
app/
  config.py          paramètres (variables d'environnement)
  ingestion.py       chargement, découpage, indexation
  vectorstore.py     Chroma local ou serveur
  llm.py             modèles Ollama (chat + embeddings)
  agent/             graphe LangGraph : state, prompts, nœuds
  api/               FastAPI
finetune/            dataset, entraînement LoRA, fusion, Modelfile Ollama
eval/                questions de test et script d'évaluation
k8s/                 manifests Kubernetes (kustomize)
tests/               tests unitaires
```

## Limites et pistes

* Sur CPU, une question prend environ 20 s (une étape `grade` par extrait) : un GPU, un modèle plus gros ou un reranker (cross-encoder) à la place de `grade` réduirait ce temps.
* La vérification par règles est stricte sur les chiffres mais ne comprend pas le sens : une réponse reformulée très librement peut être refusée.
* Pas encore de mémoire de conversation (chaque question est indépendante).
* Pas de gestion des droits par document (tous les employés voient tous les documents).
* La recherche est uniquement vectorielle : une recherche hybride (BM25 + vecteurs) aiderait pour les codes et numéros exacts (ex. « poste 4400 »).
