# Math Agent

Assistant de tutorat en mathématiques pour étudiants de classes préparatoires scientifiques. L'application expose une API Flask combinant une architecture RAG (Retrieval-Augmented Generation) basée sur les données de l'IMSP, un agent appelant des outils externes, et quatre niveaux de guidage pédagogique.

## Architecture

```
Math_agent/
├── app.py                 # Point d'entrée Flask, routes API, indexation Chroma
├── agent_tools.py         # Définition de l'agent et de ses outils (SymPy, RAG, quiz, email)
├── conversations.json     # Historique persistant des conversations
├── docs/                  # Documents sources indexés (PDF, texte, images)
├── chroma_db/             # Base vectorielle Chroma (exclue du dépôt)
├── .gitignore
└── README.md
```

## Fonctionnalités

- **Tutorat mathématique** avec 4 niveaux de guidage (indice, indice détaillé, méthode, solution complète).
- **Agent avec outils** capable de calculer (SymPy), rechercher dans les cours indexés, générer des QCM et envoyer des emails.
- **RAG basé sur les données de l'IMSP** via Chroma + FastEmbed pour les documents PDF, texte et images indexés.
- **Analyse d'images** avec LLaVA pour la transcription d'énoncés, suivie par l'agent pour la résolution.
- **Analyse de documents** (PDF, code, texte) envoyés par l'utilisateur.
- **Gestion de conversations** avec historique persistante sur disque.

## Prérequis

- Python 3.10+
- Ollama en local avec les modèles `qwen2.5:3b`, `deepseek-r1:7b` et `llava`
- Dépendances Python listées dans `requirements.txt` (à générer si absent)

## Installation

```bash
git clone https://github.com/salifouanbid/Math-agent.git
cd Math_agent
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows
# ou source venv/bin/activate  # Linux/macOS

pip install -r requirements.txt
```

## Utilisation

```bash
python app.py
```

L'API est accessible sur `http://localhost:5000`.

### Endpoints principaux

| Méthode | Route | Description |
|---------|-------|-------------|
| GET | `/` | Page d'accueil |
| GET | `/api/conversations` | Liste des conversations |
| POST | `/api/conversations/new` | Nouvelle conversation |
| GET | `/api/conversations/<id>` | Récupérer une conversation |
| DELETE | `/api/conversations/<id>` | Supprimer une conversation |
| POST | `/api/chat` | Chat textuel (agent par défaut, mode `rag` disponible) |
| POST | `/api/chat-image` | Analyse d'image mathématique |
| POST | `/api/chat-document` | Analyse de fichier (PDF, texte, code) |

### Exemple de requête chat

```json
POST /api/chat
{
  "message": "Résous x² - 5x + 6 = 0",
  "niveau": 4,
  "mode": "agent",
  "conversation_id": "optionnel"
}
```

## Niveaux de guidage

1. **Petit indice** : orientation sans solution.
2. **Indice détaillé** : méthode générale, étapes, formules rappelées.
3. **Méthode** : décomposition détaillée, une partie des calculs effectuée.
4. **Solution complète** : résolution intégrale avec justification.

## Outils de l'agent

- `calculer` : résolution, dérivation, intégration, simplification, évaluation via SymPy.
- `chercher_cours` : recherche sémantique dans les documents indexés (Chroma).
- `generer_quiz` : génération de QCM avec corrigé.
- `envoyer_email` : envoi de document par SMTP (nécessite `SMTP_USER` et `SMTP_PASS`).

## Variables d'environnement

- `SMTP_USER` : adresse email pour l'envoi de courriels.
- `SMTP_PASS` : mot de passe / token d'application SMTP.

## Structure du code

- `app.py` : serveur Flask, chargement des documents, indexation incrémentale dans Chroma, définition des routes, sélection du modèle (rapide vs robuste) selon le niveau.
- `agent_tools.py` : fabrication de l'agent LangChain, définition des 4 outils, boucle d'exécution avec limite d'étapes, consigne système.

## Remarques

La base vectorielle `chroma_db/` et le cache Python `__pycache__/` sont exclus du dépôt via `.gitignore` car ils sont régénérables et volumineux.

## Licence

Projet personnel. Aucun fichier de licence n'est inclus pour l'instant.