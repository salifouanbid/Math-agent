"""
agent_tools.py
Agent mathématique local optimisé.

Outils :
- calculer : SymPy
- chercher_cours : Chroma / RAG
- generer_quiz : Ollama
- envoyer_email : SMTP
"""

import os
import smtplib
from email.message import EmailMessage

import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)


TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _parse(texte):
    """Convertit une expression mathématique en expression SymPy."""
    return parse_expr(texte, transformations=TRANSFORMS)



def _calculer_sympy(operation, expression, variable="x"):
    """Exécute une opération symbolique et renvoie son résultat canonique."""
    v = sp.Symbol(variable)

    if operation == "resoudre":
        if "=" in expression:
            gauche, droite = expression.split("=", 1)
            eq = sp.Eq(_parse(gauche), _parse(droite))
        else:
            eq = _parse(expression)
        resultat = sp.solve(eq, v)
    elif operation == "deriver":
        resultat = sp.diff(_parse(expression), v)
    elif operation == "integrer":
        resultat = sp.integrate(_parse(expression), v)
    elif operation == "simplifier":
        resultat = sp.simplify(_parse(expression))
    elif operation == "evaluer":
        resultat = sp.N(_parse(expression))
    else:
        raise ValueError(f"Opération inconnue : {operation}")

    return f"Résultat : {resultat}\nLaTeX : {sp.latex(resultat)}"


def verifier_trace_calculs(trace):
    """Rejoue les appels SymPy et compare les sorties de la trace.

    Ce contrôle certifie uniquement que les sorties des outils SymPy sont
    reproductibles. Il ne certifie pas toute la démonstration rédigée par l'IA.
    """
    controles = []
    erreurs = []
    for entree in trace or []:
        if entree.get("outil") != "calculer":
            continue
        args = entree.get("args", {})
        try:
            resultat_recalcule = _calculer_sympy(
                args.get("operation", ""),
                args.get("expression", ""),
                args.get("variable", "x"),
            )
            resultat_agent = str(entree.get("resultat", ""))
            concordant = resultat_recalcule == resultat_agent
            controles.append({
                "operation": args.get("operation"),
                "expression": args.get("expression"),
                "concordant": concordant,
            })
            if not concordant:
                erreurs.append(
                    f"Résultat non concordant pour {args.get('operation')} "
                    f"({args.get('expression')}). Résultat recalculé : {resultat_recalcule}"
                )
        except Exception as exc:
            controles.append({
                "operation": args.get("operation"),
                "expression": args.get("expression"),
                "concordant": False,
            })
            erreurs.append(f"Impossible de vérifier un calcul SymPy : {exc}")

    return {
        "a_des_calculs": bool(controles),
        "valide": bool(controles) and not erreurs,
        "controles": controles,
        "erreurs": erreurs,
    }


def creer_agent(retriever, llm_texte):
    """
    Crée l'agent mathématique.

    retriever : moteur de recherche documentaire.
    llm_texte : instance ChatOllama configurée dans app.py.
    """

    # --------------------------------------------------
    # 1. OUTIL DE CALCUL SYMBOLIQUE
    # --------------------------------------------------

    @tool
    def calculer(
        operation: str,
        expression: str,
        variable: str = "x"
    ) -> str:
        """Effectue un calcul symbolique exact avec SymPy.

        Opérations : resoudre, deriver, integrer, simplifier, evaluer.
        Les puissances s'écrivent avec ** (exemple : x**2).
        """
        try:
            return _calculer_sympy(operation, expression, variable)
        except Exception as e:
            return f"Erreur de calcul : {str(e)}"

    # --------------------------------------------------
    # 2. RECHERCHE DANS LES COURS
    # --------------------------------------------------

    @tool
    def chercher_cours(requete: str) -> str:
        """Recherche des informations dans les cours indexés."""

        try:
            docs = retriever.invoke(requete)

            if not docs:
                return "Aucun document pertinent trouvé."

            return "\n---\n".join(
                f"[{d.metadata.get('source', '?')}]\n"
                f"{d.page_content}"
                for d in docs
            )

        except Exception as e:
            return f"Erreur de recherche : {str(e)}"

    # --------------------------------------------------
    # 3. GÉNÉRATION DE QUIZ
    # --------------------------------------------------

    @tool
    def generer_quiz(
        sujet: str,
        nb_questions: int = 3
    ) -> str:
        """Génère un QCM mathématique avec son corrigé."""

        nb_questions = max(1, min(nb_questions, 10))

        consigne = f"""
        Crée un QCM de {nb_questions} questions sur :
        {sujet}

        Contraintes :
        - Quatre propositions A, B, C et D.
        - Une seule bonne réponse par question.
        - Corrigé à la fin.
        - Explications courtes.
        - Réponds en français.
        """

        try:
            return llm_texte.invoke(consigne).content

        except Exception as e:
            return f"Erreur de génération du quiz : {str(e)}"

    # --------------------------------------------------
    # 4. ENVOI D'EMAIL
    # --------------------------------------------------

    @tool
    def envoyer_email(
        destinataire: str,
        sujet: str,
        contenu: str
    ) -> str:
        """Envoie un document ou un corrigé par email."""

        user = os.getenv("SMTP_USER")
        mdp = os.getenv("SMTP_PASS")

        if not user or not mdp:
            return (
                "Email non configuré. "
                "Variables SMTP_USER et SMTP_PASS manquantes."
            )

        try:
            msg = EmailMessage()

            msg["From"] = user
            msg["To"] = destinataire
            msg["Subject"] = sujet

            msg.set_content(contenu)

            with smtplib.SMTP_SSL(
                "smtp.gmail.com", 465
            ) as serveur:

                serveur.login(user, mdp)
                serveur.send_message(msg)

            return f"Email envoyé à {destinataire}."

        except Exception as e:
            return f"Erreur lors de l'envoi : {str(e)}"

    # --------------------------------------------------
    # 5. ENREGISTREMENT DES OUTILS
    # --------------------------------------------------

    outils = [
        calculer,
        chercher_cours,
        generer_quiz,
        envoyer_email,
    ]

    par_nom = {
        outil.name: outil
        for outil in outils
    }

    # On réutilise le modèle transmis par app.py.
    # Aucun nouveau modèle Ollama n'est créé ici.
    llm = llm_texte.bind_tools(outils)

    # --------------------------------------------------
    # 6. CONSIGNE PRINCIPALE
    # --------------------------------------------------

    consigne_systeme = """
    Tu es un agent tuteur de mathématiques de niveau supérieur,
    spécialisé dans l'accompagnement des étudiants en classes
    préparatoires scientifiques.

    Réponds toujours en français.

    RÈGLES :

    1. CALCULS
    Pour toute résolution, dérivation ou intégration,
    utilise l'outil calculer.

    Ne prétends jamais avoir effectué un calcul avec SymPy
    si tu n'as pas réellement appelé l'outil.

    2. COURS
    Utilise chercher_cours lorsqu'une recherche dans
    les documents de l'étudiant est nécessaire.

    Ne fabrique jamais une référence à un cours.

    3. QUIZ
    Utilise generer_quiz lorsqu'un quiz est demandé.

    4. EMAIL
    Utilise envoyer_email uniquement lorsque l'étudiant
    demande explicitement un envoi.

    5. PÉDAGOGIE
    Explique les étapes de manière claire et rigoureuse.

    Respecte strictement le niveau de guidage fourni.

    6. LATEX
    Lorsqu'un document LaTeX est demandé, fournis
    un code complet et compilable.

    Évite les répétitions et les longues introductions.
    """

    # --------------------------------------------------
    # 7. EXÉCUTION DE L'AGENT
    # --------------------------------------------------

    def executer(
        question,
        historique="",
        guidance="",
        max_etapes=6
    ):
        """
        Retourne :
        (réponse, trace_des_outils)

        max_etapes limite les cycles de décision du modèle.
        """

        msgs = [
            SystemMessage(
                content=(
                    consigne_systeme
                    + "\n\nNIVEAU DE GUIDAGE :\n"
                    + guidance
                    + "\n\nHISTORIQUE :\n"
                    + historique
                )
            ),
            HumanMessage(content=question),
        ]

        trace = []

        for etape in range(max_etapes):

            try:
                # Appel du modèle
                ai = llm.invoke(msgs)

                msgs.append(ai)

                # Le modèle a terminé sa réponse
                if not ai.tool_calls:
                    return ai.content, trace

                # Exécution des outils demandés
                for appel in ai.tool_calls:

                    nom = appel["name"]
                    arguments = appel["args"]

                    outil = par_nom.get(nom)

                    if outil is None:
                        resultat = f"Outil inconnu : {nom}"

                    else:
                        try:
                            resultat = outil.invoke(arguments)

                        except Exception as e:
                            resultat = (
                                f"Erreur de l'outil {nom} : {str(e)}"
                            )

                    # Historique des outils utilisés
                    trace.append({
                        "outil": nom,
                        "args": arguments,
                        # Ne pas tronquer les résultats SymPy : le vérificateur doit
                    # pouvoir comparer la sortie complète au recalcul.
                    "resultat": str(resultat) if nom == "calculer" else str(resultat)[:500],
                    })

                    # Retour du résultat au modèle
                    msgs.append(
                        ToolMessage(
                            content=str(resultat),
                            tool_call_id=appel["id"],
                        )
                    )

            except Exception as e:
                print(
                    f"[ERREUR AGENT - étape {etape + 1}] {e}",
                    flush=True
                )

                return (
                    "Une erreur est survenue pendant "
                    "le traitement de ta demande.",
                    trace
                )

        return (
            "Le nombre maximal d'étapes a été atteint. "
            "Essaie de préciser ta demande.",
            trace
        )

    return executer