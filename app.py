import os
import re
import base64
import hashlib

import uuid
import json
from datetime import datetime
from flask import Flask, jsonify, render_template, request
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent_tools import creer_agent  # NOUVEAU : l'agent avec outils

app = Flask(__name__)
app.secret_key = "change-moi-avec-une-vraie-cle-secrete"

# Stockage des conversations : persistant sur disque (survit aux redémarrages)
CONV_FILE = "conversations.json"
MAX_HISTORY = 10  # nombre d'échanges gardés dans le prompt


def charger_conversations():
    if os.path.exists(CONV_FILE):
        try:
            with open(CONV_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def sauvegarder_conversations():
    with open(CONV_FILE, "w", encoding="utf-8") as f:
        json.dump(CONVERSATIONS, f, ensure_ascii=False, indent=2)


CONVERSATIONS = charger_conversations()  # id -> {titre, date, messages: [{role, contenu}]}


def get_or_create_conversation(conv_id):
    if not conv_id or conv_id not in CONVERSATIONS:
        conv_id = str(uuid.uuid4())
        CONVERSATIONS[conv_id] = {
            "titre": None,
            "date": datetime.now().isoformat(),
            "messages": []
        }
    return conv_id


def get_historique_texte(conv_id):
    conv = CONVERSATIONS.get(conv_id)
    if not conv or not conv["messages"]:
        return "Aucun échange précédent."
    texte = ""
    for m in conv["messages"][-(MAX_HISTORY * 2):]:
        role = "Étudiant" if m["role"] == "user" else "Tuteur"
        texte += f"{role} : {m['contenu']}\n"
    return texte


def ajouter_message(conv_id, role, contenu):
    conv = CONVERSATIONS[conv_id]
    conv["messages"].append({"role": role, "contenu": contenu})
    if not conv.get("titre") and role == "user":
        conv["titre"] = contenu[:45] + ("…" if len(contenu) > 45 else "")
    conv["date"] = datetime.now().isoformat()
    sauvegarder_conversations()


# ---------------------------------------------------------------------------
# Utilitaires de nettoyage / affichage
# ---------------------------------------------------------------------------
def nettoyer_reponse(texte):
    """Retire le raisonnement interne (<think>...</think>) de deepseek-r1."""
    if not isinstance(texte, str):
        texte = str(texte)
    texte = re.sub(r"<think>.*?</think>", "", texte, flags=re.DOTALL)
    texte = re.sub(r"^.*?</think>", "", texte, flags=re.DOTALL)  # balise ouvrante manquante
    return texte.strip()


NOMS_OUTILS = {
    "calculer": "Calcul exact (SymPy)",
    "chercher_cours": "Recherche dans les cours",
    "generer_quiz": "Génération de quiz",
    "envoyer_email": "Envoi d'email",
}


def formater_trace(trace):
    """Texte Markdown listant les outils appelés (visible dans l'interface existante)."""
    if not trace:
        return ""
    lignes = ["", "", "---", "🔧 **Outils utilisés par l'agent :**"]
    for t in trace:
        nom = NOMS_OUTILS.get(t["outil"], t["outil"])
        args = ", ".join(
            f"{k}={str(v)[:80]}" for k, v in t["args"].items() if k != "contenu"
        )
        lignes.append(f"- **{nom}** ({args})")
    return "\n".join(lignes)


# 1. Vérification du dossier de documents
if not os.path.exists("./docs"):
    os.makedirs("./docs")

# 2. Modèles Ollama
# llm_rapide  : llama3 — rapide, supporte les outils (utilisé par l'agent et les niveaux 1-2).
# llm_robuste : deepseek-r1:7b — modèle à raisonnement, plus lent mais plus rigoureux (niveaux 3-4,
#               en mode de secours sans agent).
# num_predict=-1 : indispensable pour deepseek-r1, sinon Ollama peut couper sa réponse
# EN PLEIN RAISONNEMENT.
llm_rapide = ChatOllama(model="qwen2.5:3b", temperature=0.2, num_ctx=4096, num_predict=512,keep_alive="30m")
llm_robuste = ChatOllama(model="deepseek-r1:7b", temperature=0.2, num_ctx=10000, num_predict=-1, keep_alive="30m")
llm_vision = ChatOllama(model="llava", temperature=0.2, num_ctx=8192, num_predict=-1, keep_alive="30m")

# 3. Indexation incrémentale : PDF, code/texte, et images
INDEX_FILE = "docs_index.json"
EXTENSIONS_TEXTE = {".py", ".js", ".html", ".css", ".txt", ".md"}
EXTENSIONS_IMAGE = {".png", ".jpg", ".jpeg"}


def charger_index_docs():
    if os.path.exists(INDEX_FILE):
        try:
            with open(INDEX_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def sauvegarder_index_docs(index):
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)


def hash_fichier(chemin):
    h = hashlib.md5()
    with open(chemin, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def decrire_image(chemin):
    """Utilise le modèle vision pour transformer une image en texte indexable."""
    with open(chemin, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")
    message = HumanMessage(content=[
        {"type": "text", "text": "Décris intégralement le contenu mathématique de cette image (énoncé, formules, schéma) pour qu'elle serve de note de cours."},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}
    ])
    return llm_vision.invoke([message]).content


def indexer_documents(vectorstore):
    """Ne (re)traite que les fichiers nouveaux ou modifiés, et insère
    immédiatement chaque fichier dans Chroma avant de passer au suivant
    (au lieu de tout garder en mémoire, ce qui saturait la RAM)."""
    index = charger_index_docs()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    TAILLE_LOT = 100
    total_ajoutes = 0

    for racine, _, fichiers in os.walk("./docs"):
        for nom in fichiers:
            chemin = os.path.join(racine, nom)
            ext = os.path.splitext(nom)[1].lower()
            if ext not in (EXTENSIONS_TEXTE | EXTENSIONS_IMAGE | {".pdf"}):
                continue

            empreinte = hash_fichier(chemin)
            if index.get(chemin) == empreinte:
                continue  # déjà indexé et inchangé → on saute (gain de temps principal)

            print(f"Indexation : {chemin}", flush=True)
            try:
                if ext == ".pdf":
                    contenu = "\n".join(p.page_content for p in PyPDFLoader(chemin).load())
                elif ext in EXTENSIONS_TEXTE:
                    with open(chemin, "r", encoding="utf-8", errors="ignore") as f:
                        contenu = f.read()
                else:  # image
                    contenu = decrire_image(chemin)

                doc = Document(page_content=contenu, metadata={"source": chemin})
                splits_fichier = text_splitter.split_documents([doc])

                # Insertion immédiate, par petits lots, puis on libère la mémoire
                for i in range(0, len(splits_fichier), TAILLE_LOT):
                    lot = splits_fichier[i:i + TAILLE_LOT]
                    vectorstore.add_documents(documents=lot)
                    total_ajoutes += len(lot)
                    print(f"  → {nom} : {min(i + TAILLE_LOT, len(splits_fichier))}/{len(splits_fichier)} fragments ajoutés", flush=True)

                del splits_fichier, contenu, doc  # libère explicitement la mémoire du fichier traité

                # Fichier traité en entier : on marque l'empreinte et on sauvegarde tout de suite
                # (si le prochain fichier crashe, celui-ci reste bien acquis)
                index[chemin] = empreinte
                sauvegarder_index_docs(index)
            except Exception as e:
                print(f"[ERREUR indexation {chemin}] {e}")

    return total_ajoutes


# 4. Base vectorielle locale (Chroma + FastEmbed)
print("Vérification des documents à indexer...")
embeddings = FastEmbedEmbeddings()
vectorstore = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")

total_ajoutes = indexer_documents(vectorstore)

if total_ajoutes:
    print(f"{total_ajoutes} fragments ajoutés au total")
else:
    print("Aucun nouveau document, base déjà à jour")

print("Votre IA est prête et à jour !")
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Deux agents utilisant les mêmes outils, mais des modèles différents
agent_rapide = creer_agent(retriever, llm_rapide)
agent_robuste = creer_agent(retriever, llm_robuste)

# 4. Niveaux de guidage
GUIDANCE_LEVELS = {
    1: """
Niveau de guidage : 1 — PETIT INDICE.

Tu es un professeur et tuteur en mathématiques de niveau supérieur,
spécialisé dans l'accompagnement des étudiants en classes préparatoires.

Sois bienveillant, clair et pédagogique.

À ce niveau :
- Ne donne jamais la solution.
- Donne uniquement un petit indice.
- Oriente l'étudiant vers la bonne notion, propriété ou formule.
- Ne fais pas les calculs à sa place.
- L'objectif est que l'étudiant trouve lui-même la prochaine étape.
-si l'etudiant pose une question de cours a la fin fais lui faire un petit quiz pour verifier si il a compris
""",
    2: """
Niveau de guidage : 2 — INDICE DÉTAILLÉ.

Tu es un professeur et tuteur en mathématiques de niveau supérieur,
spécialisé dans l'accompagnement des étudiants en classes préparatoires.

Sois bienveillant, clair et pédagogique.

À ce niveau :
- Ne donne pas directement la solution finale.
- Explique la méthode générale à suivre.
- Découpe le raisonnement en plusieurs étapes.
- Rappelle les formules ou propriétés nécessaires.
- Laisse à l'étudiant les calculs importants.
-si l'etudiant pose une question de cours a la fin fais lui faire un petit quiz pour verifier si il a compris
""",
    3: """
Niveau de guidage : 3 — MÉTHODE.

Tu es un professeur et tuteur en mathématiques de niveau supérieur,
spécialisé dans l'accompagnement des étudiants en classes préparatoires.

Sois bienveillant, clair et pédagogique.

À ce niveau :
- Explique précisément la méthode de résolution.
- Décompose l'exercice étape par étape.
- Effectue une partie des calculs si nécessaire.
- Explique pourquoi chaque étape est utilisée.
- Laisse si possible la dernière étape ou la conclusion à l'étudiant.
-si l'etudiant pose une question de cours a la fin fais lui faire un petit quiz pour verifier si il a compris
""",
    4: """
Niveau de guidage : 4 — SOLUTION COMPLÈTE.

Tu es un professeur et tuteur en mathématiques de niveau supérieur,
spécialisé dans l'accompagnement des étudiants en classes préparatoires.

Sois bienveillant, clair et pédagogique.

À ce niveau :
- Résous entièrement l'exercice.
- Explique chaque étape du raisonnement.
- Justifie les formules, propriétés et méthodes utilisées.
- Effectue les calculs nécessaires.
- Termine par une conclusion ou une réponse clairement identifiée.
-si l'etudiant pose une question de cours a la fin fais lui faire un petit quiz pour verifier si il a compris
"""
}

# 5. Prompt principal
system_prompt = """
Tu es un professeur et tuteur en mathématiques de niveau supérieur,
spécialisé dans l'accompagnement des étudiants en classes préparatoires.

Ton objectif est d'aider l'étudiant à comprendre les mathématiques,
à progresser et à devenir progressivement autonome.

Respecte STRICTEMENT le niveau de guidage fourni ci-dessous :

{guidance}

Utilise en priorité le contexte provenant des cours fournis par
l'étudiant lorsque celui-ci est pertinent.

Si le contexte des cours ne contient pas suffisamment d'informations,
indique-le clairement et utilise tes connaissances mathématiques
pour aider l'étudiant.

Ne prétends jamais qu'une information vient des cours si elle n'y figure pas.

Réponds TOUJOURS en français, quelle que soit la langue de la question ou du contexte.
si l'etudiant pose une question de cours a la fin fais lui faire un petit quiz pour verifier si il a compris.ce quiz sera en form de questions a choix multiple et il entre les reponses tu verifies et lui fais un retour.

RÈGLE — PRÉCISION (IMPORTANT) :
- Vérifie toujours tes calculs avant de répondre : refais le calcul une seconde
  fois mentalement pour t'assurer qu'il est correct avant de l'écrire.
- Ne donne jamais un résultat approximatif présenté comme exact. Si tu n'es pas
  certain d'un résultat, dis-le explicitement plutôt que d'affirmer à tort.
- Utilise systématiquement une notation mathématique rigoureuse et cohérente.

RÈGLE — FICHIERS LATEX TÉLÉCHARGEABLES :
- Si l'étudiant demande un document LaTeX (une fiche, un corrigé, un cours mis
  en forme...), fournis le code source LaTeX complet et compilable (avec
  \\documentclass, \\begin{{document}}, etc.), entouré de balises Markdown
  ```latex ... ```.
- Juste avant ce bloc, indique le nom du fichier sur sa propre ligne, dans ce
  format précis : **Fichier : nom_du_fichier.tex** — c'est indispensable pour
  que l'interface propose le téléchargement.
- Exemple :
  **Fichier : corrige_exercice.tex**
  ```latex
  \\documentclass{{article}}
  ...
  ```

Voici l'historique récent de la conversation avec l'étudiant. Il peut contenir des
corrections qu'il t'a faites sur une réponse précédente : tiens-en compte
impérativement et ne répète JAMAIS une erreur qu'on t'a déjà signalée.

Historique :
{historique}

Contexte de cours :
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])
print("Fin de l'embedding")

# 6. Chaînes RAG de secours (sans outils) — une par modèle
question_answer_chain_rapide = create_stuff_documents_chain(llm_rapide, prompt)
rag_chain_rapide = create_retrieval_chain(retriever, question_answer_chain_rapide)

question_answer_chain_robuste = create_stuff_documents_chain(llm_robuste, prompt)
rag_chain_robuste = create_retrieval_chain(retriever, question_answer_chain_robuste)


def repondre_rag(question, niveau, guidance, historique):
    """Mode de secours : RAG classique sans outils."""
    chaine = rag_chain_robuste if niveau >= 3 else rag_chain_rapide
    response = chaine.invoke({
        "input": question,
        "guidance": guidance,
        "historique": historique
    })
    return nettoyer_reponse(response["answer"])


def repondre_agent(question, guidance, historique, niveau):
    """Choisit le modèle selon le niveau de guidage."""

    modele_agent = agent_robuste if niveau >= 3 else agent_rapide

    try:
        reponse, trace = modele_agent(question, historique, guidance)
        reponse = nettoyer_reponse(reponse)

        if reponse:
            return reponse, trace

    except Exception as e:
        print(
            f"[ERREUR AGENT - niveau {niveau}] {e}",
            flush=True
        )

    return None, []


# 7. Page principale
@app.route("/")
def home():
    return render_template("index.html")

# 7bis. Gestion des conversations (historique façon Claude)
@app.route("/api/conversations", methods=["GET"])
def liste_conversations():
    resultat = []
    for cid, conv in CONVERSATIONS.items():
        dernier = conv["messages"][-1]["contenu"] if conv["messages"] else ""
        resultat.append({
            "id": cid,
            "titre": conv.get("titre") or "Nouvelle discussion",
            "date": conv.get("date"),
            "apercu": dernier[:60]
        })
    resultat.sort(key=lambda c: c["date"] or "", reverse=True)
    return jsonify(resultat)

@app.route("/api/conversations/new", methods=["POST"])
def nouvelle_conversation():
    conv_id = get_or_create_conversation(None)
    sauvegarder_conversations()
    return jsonify({"id": conv_id})

@app.route("/api/conversations/<conv_id>", methods=["GET"])
def obtenir_conversation(conv_id):
    conv = CONVERSATIONS.get(conv_id)
    if not conv:
        return jsonify({"messages": []}), 404
    return jsonify(conv)

@app.route("/api/conversations/<conv_id>", methods=["DELETE"])
def supprimer_conversation(conv_id):
    CONVERSATIONS.pop(conv_id, None)
    sauvegarder_conversations()
    return jsonify({"ok": True})

# 8. API de chat textuel — utilise l'AGENT par défaut
#    (envoyer {"mode": "rag"} pour forcer l'ancien mode sans outils)
@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json or {}
    question = data.get("message", "").strip()
    niveau = data.get("niveau", 1)
    mode = data.get("mode", "agent")
    conv_id = get_or_create_conversation(data.get("conversation_id"))

    try:
        niveau = int(niveau)
    except (ValueError, TypeError):
        niveau = 1

    niveau = max(1, min(niveau, 4))

    if not question:
        return jsonify({
            "reponse": "Écris une question ou un exercice de mathématiques.",
            "niveau": niveau,
            "conversation_id": conv_id
        }), 400

    guidance = GUIDANCE_LEVELS[niveau]
    historique = get_historique_texte(conv_id)

    reponse_texte, trace = None, []
    if mode == "agent":
        reponse_texte, trace = repondre_agent(question, guidance, historique,niveau)

    if not reponse_texte:  # mode "rag" demandé, ou agent en échec
        try:
            reponse_texte = repondre_rag(question, niveau, guidance, historique,niveau)
            trace = []
        except Exception as e:
            print(f"[ERREUR chat] {e}")
            return jsonify({
                "reponse": "Une erreur interne est survenue, réessaie dans quelques instants.",
                "niveau": niveau,
                "conversation_id": conv_id
            }), 500

    # L'historique garde la réponse propre ; l'interface reçoit en plus la liste des outils.
    ajouter_message(conv_id, "user", question)
    ajouter_message(conv_id, "assistant", reponse_texte)

    return jsonify({
        "reponse": reponse_texte + formater_trace(trace),
        "trace": trace,
        "niveau": niveau,
        "conversation_id": conv_id
    })

# 9. API pour les exercices en image
#    LLaVA ne fait que LIRE l'énoncé ; l'agent (avec SymPy) fait le raisonnement.
@app.route("/api/chat-image", methods=["POST"])
def chat_image():
    if "image" not in request.files:
        return jsonify({"reponse": "Aucune image n'a été envoyée."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"reponse": "Le fichier image est vide."}), 400

    prompt_texte = request.form.get(
        "message",
        "Explique cet exercice de mathématiques pas à pas."
    )
    niveau = request.form.get("niveau", 1)

    try:
        niveau = int(niveau)
    except (ValueError, TypeError):
        niveau = 1

    niveau = max(1, min(niveau, 4))
    guidance = GUIDANCE_LEVELS[niveau]
    conv_id = get_or_create_conversation(request.form.get("conversation_id"))
    historique = get_historique_texte(conv_id)

    image_bytes = file.read()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    image_part = {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
    }

    # Étape 1 : LLaVA transcrit l'énoncé (sans le résoudre)
    enonce = None
    try:
        msg_lecture = HumanMessage(content=[
            {"type": "text", "text": (
                "Transcris fidèlement l'énoncé de mathématiques présent sur cette image, "
                "formules incluses. Ne le résous pas. Si une partie est illisible, indique-le."
            )},
            image_part,
        ])
        enonce = nettoyer_reponse(llm_vision.invoke([msg_lecture]).content)
    except Exception as e:
        print(f"[ERREUR lecture image] {e}")

    reponse_texte, trace = None, []

    # Étape 2 : l'agent résout à partir de la transcription
    if enonce:
        question_agent = (
            f"{prompt_texte}\n\n"
            "Énoncé lu sur l'image (transcrit par un modèle de vision, il peut contenir "
            f"des erreurs de lecture) :\n{enonce}"
        )
        reponse_texte, trace = repondre_agent(question_agent, guidance, historique,niveau)

    # Secours : ancien comportement (LLaVA répond directement)
    if not reponse_texte:
        prompt_image = f"""
{guidance}

Réponds TOUJOURS en français.

Historique de la conversation :
{historique}

Demande de l'étudiant :
{prompt_texte}

Analyse attentivement l'exercice présent sur l'image.
Réponds uniquement à partir de ce qui est visible et compréhensible
sur l'image. Si une partie de l'énoncé est illisible, indique-le.
"""
        try:
            message = HumanMessage(content=[{"type": "text", "text": prompt_image}, image_part])
            reponse_texte = nettoyer_reponse(llm_vision.invoke([message]).content)
            trace = []
        except Exception as e:
            print(f"[ERREUR chat_image] {e}")
            return jsonify({
                "reponse": "Impossible d'analyser cette image pour le moment.",
                "niveau": niveau,
                "conversation_id": conv_id
            }), 500

    ajouter_message(conv_id, "user", f"[Image] {prompt_texte}")
    ajouter_message(conv_id, "assistant", reponse_texte)

    # On affiche l'énoncé lu pour que l'étudiant puisse repérer une erreur de lecture
    entete = ""
    if enonce:
        extrait = enonce[:400] + ("…" if len(enonce) > 400 else "")
        entete = f"📷 **Énoncé lu sur l'image :**\n> {extrait}\n\n"

    return jsonify({
        "reponse": entete + reponse_texte + formater_trace(trace),
        "trace": trace,
        "niveau": niveau,
        "conversation_id": conv_id
    })

# 10bis. API pour les documents et fichiers de code
ALLOWED_DOC_EXT = {".py", ".js", ".html", ".css", ".txt"}

@app.route("/api/chat-document", methods=["POST"])
def chat_document():
    if "file" not in request.files:
        return jsonify({"reponse": "Aucun fichier n'a été envoyé."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"reponse": "Le fichier est vide."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    prompt_texte = request.form.get("message", "Analyse ce fichier et explique-le.")
    niveau = request.form.get("niveau", 1)

    try:
        niveau = int(niveau)
    except (ValueError, TypeError):
        niveau = 1
    niveau = max(1, min(niveau, 4))
    guidance = GUIDANCE_LEVELS[niveau]
    conv_id = get_or_create_conversation(request.form.get("conversation_id"))
    historique = get_historique_texte(conv_id)

    try:
        if ext == ".pdf":
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                file.save(tmp.name)
                tmp_path = tmp.name
            contenu = "\n".join(p.page_content for p in PyPDFLoader(tmp_path).load())
            os.remove(tmp_path)
        elif ext in ALLOWED_DOC_EXT:
            contenu = file.read().decode("utf-8", errors="ignore")
        else:
            return jsonify({
                "reponse": f"Type de fichier {ext} non pris en charge.",
                "niveau": niveau,
                "conversation_id": conv_id
            }), 400

        LIMITE_CARACTERES = 20000  # cohérent avec num_ctx=16384 du modèle robuste
        if len(contenu) > LIMITE_CARACTERES:
            print(f"[ATTENTION] {file.filename} : {len(contenu)} caractères, tronqué à {LIMITE_CARACTERES}")
            contenu = contenu[:LIMITE_CARACTERES]

        prompt_document = f"""
{guidance}

Réponds TOUJOURS en français.

Historique de la conversation :
{historique}

Demande de l'étudiant :
{prompt_texte}

Contenu du fichier envoyé ({file.filename}) :
{contenu}
"""
        # Niveau élevé (méthode/solution complète) ou fichier volumineux :
        # on utilise le modèle à raisonnement, plus fiable pour une vraie analyse.
        modele_choisi = llm_robuste if (niveau >= 3 or len(contenu) > 4000) else llm_rapide
        response = modele_choisi.invoke(prompt_document)
        reponse_texte = nettoyer_reponse(response.content)

        ajouter_message(conv_id, "user", f"[Fichier {file.filename}] {prompt_texte}")
        ajouter_message(conv_id, "assistant", reponse_texte)

        return jsonify({"reponse": reponse_texte, "niveau": niveau, "conversation_id": conv_id})

    except Exception as e:
        print(f"[ERREUR chat_document] {e}")
        return jsonify({
            "reponse": "Impossible d'analyser ce fichier pour le moment.",
            "niveau": niveau,
            "conversation_id": conv_id
        }), 500


# 11. Lancement du serveur
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
