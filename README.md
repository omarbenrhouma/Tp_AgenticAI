# 🌸 Classification des fleurs Iris – Système de Science des Données Multi-Agent

Un système d'IA Agentique utilisant CrewAI et LLaMA qui automatise les workflows de science des données avec des agents spécialisés, appliqué à la classification des fleurs Iris.

## Aperçu

Ce projet illustre l'utilisation du **paradigme Agentic AI** pour un problème classique de **classification en machine learning** : la prédiction de l'espèce d'une fleur Iris à partir de ses caractéristiques morphologiques. Il implémente un système à 4 agents pour l'analyse de science des données de bout en bout :

- **Planificateur de Projet** : Structure le plan d'analyse à partir des exigences métier
- **Analyste de Données** : Effectue une analyse exploratoire des données (EDA) en utilisant des outils personnalisés
- **Agent de Modélisation** : Propose des modèles de base et des stratégies d'évaluation
- **Rédacteur de Rapport** : Synthétise les conclusions dans un rapport technique en Markdown

L'objectif principal n'est pas uniquement d'obtenir une bonne performance de classification, mais de démontrer une architecture multi-agents collaborative capable de planifier, explorer et rapporter automatiquement.

## Fonctionnalités

✅ **Outils Personnalisés** : Lecteur CSV et calculateur de statistiques de données pour l'analyse du jeu de données Iris  
✅ **Workflow Séquentiel** : Les agents travaillent dans un ordre logique avec passage de contexte  
✅ **Rapports Markdown** : Sortie technique structurée prête pour les parties prenantes  
✅ **Intégration LLaMA** : Utilise des modèles LLaMA locaux/distants via Hugging Face  
✅ **Automatisation Complète** : De l'EDA à la génération de rapport, sans intervention manuelle  

## Démarrage Rapide

### Prérequis
- Python 3.8+
- CrewAI, LLaMA et dépendances (voir `requirements.txt`)

### Utilisation
Modifiez `main.py` avec le contexte du projet Iris :

```python
business_context = "Classification des espèces de fleurs Iris basée sur leurs caractéristiques morphologiques"
csv_path = "data/iris.csv"
```

Exécutez l'analyse :

```bash
python main.py
```

Le rapport final est enregistré dans `report_final.md`.

## Jeu de Données

- **Nom** : Iris Flower Dataset
- **Nombre d'observations** : 150
- **Nombre de classes** : 3 (Setosa, Versicolor, Virginica)
- **Variables explicatives** : Longueur et largeur des sépales, longueur et largeur des pétales
- **Type de tâche** : Classification multi-classes supervisée

## Technologies Utilisées

- Python 3
- CrewAI
- LiteLLM
- Hugging Face Inference API
- Meta-LLaMA-3-8B-Instruct
- pandas
- scikit-learn
- pydantic

## Structure du Projet

```
├── agents.py              # 4 agents spécialisés
├── tools.py               # Outils personnalisés (lecture CSV, statistiques)
├── crew_setup.py          # Définitions des tâches et configuration de l'équipe
├── main.py                # Point d'entrée du workflow
├── llama_llm.py           # Configuration du LLM (Hugging Face)
├── settings.py            # Clés API et configuration
├── prepare_iris_csv.py    # Génération du fichier iris.csv
├── data/
│   └── iris.csv           # Jeu de données Iris
├── report_final.md        # Rapport technique généré
├── README.md              # Documentation du projet
└── requirements.txt       # Dépendances Python
```

## Exemple de Workflow

- **Planification** : Reçoit le contexte métier → crée un plan d'analyse détaillé pour la classification Iris
- **EDA** : Analyse le CSV Iris → fournit des insights sur les données et une évaluation de la qualité
- **Modélisation** : Propose des modèles de base (e.g., KNN, SVM) → définit les métriques d'évaluation (accuracy, F1-score)
- **Rapport** : Assemble toutes les conclusions → génère un rapport en markdown avec visualisations et recommandations

## Objectifs Pédagogiques

- Comprendre le fonctionnement d'un **système Agentic AI**
- Implémenter un **workflow multi-agents collaboratif**
- Automatiser les étapes classiques d'un projet Data Science : EDA, choix de modèles, métriques, rapport
- Manipuler un LLM via une **API d'inférence** (Hugging Face)

## Principe de l'Agentic AI

Contrairement à une approche classique où un seul script exécute toutes les étapes, ce projet adopte une approche **agentique** :

👉 Chaque **agent** possède :
- Un **rôle clair**
- Un **objectif spécifique**
- Des **outils** pour agir sur les données

Les agents coopèrent pour atteindre un objectif global, sans logique procédurale rigide.

## Exécution du Projet

### 1. Création de l'environnement virtuel
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configuration des variables d'environnement
Créez un fichier `.env` ou définissez les variables :

```
HUGGINGFACE_API_KEY=hf_xxxxxxxxxxxxxxxxx
HF_MODEL=huggingface/meta-llama/Meta-Llama-3-8B-Instruct
```

### 3. Lancement
```bash
python main.py
```

## Notes

- Personnalisez les paramètres des agents (itérations, limites de tokens) dans `agents.py`
- Ajoutez plus d'outils dans `tools.py` si nécessaire
- Modifiez les descriptions des tâches dans `crew_setup.py` pour différents types de problèmes
- Le projet peut être adapté à d'autres jeux de données en modifiant `csv_path` et `business_context`
