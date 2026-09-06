// ==================== Utilitaires ====================

// Empêche l'injection de code dans les messages utilisateur
function escapeHTML(str) {
    return str.replace(/[&<>'"]/g,
        tag => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[tag] || tag)
    );
}

async function handleKeyPress(event) {
    // Entrée seule = envoyer ; Maj+Entrée = aller à la ligne (comme sur mobile)
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        envoyerMessage();
    }
}

// Agrandit automatiquement la zone de texte au fur et à mesure de la saisie,
// pour que tu puisses toujours relire tout ce que tu écris (jusqu'à une
// hauteur max définie en CSS, au-delà de laquelle ça défile).
function ajusterHauteurTextarea(el) {
    el.style.height = "auto";
    el.style.height = el.scrollHeight + "px";
}

function reinitialiserHauteurTextarea() {
    const input = document.getElementById("user-input");
    input.style.height = "auto";
}

if (window.marked) {
    // breaks:false (et non true) : essentiel pour MathJax — l'option breaks
    // transforme les retours à la ligne simples en <br>, ce qui coupe les
    // formules en deux morceaux de texte distincts et empêche MathJax de
    // retrouver le $ de fermeture d'une formule.
    marked.setOptions({ breaks: false, gfm: true });
}

// Correspondance langage → extension de fichier pour le téléchargement
const EXTENSIONS_LANGUE = {
    python: "py", py: "py",
    javascript: "js", js: "js",
    html: "html", htm: "html",
    css: "css",
    json: "json",
    java: "java",
    c: "c", cpp: "cpp", "c++": "c++",
    sql: "sql",
    bash: "sh", sh: "sh", shell: "sh",
    markdown: "md", md: "md",
    latex: "tex", tex: "tex"
};

function telechargerCode(code, langue, nomFichier) {
    const ext = EXTENSIONS_LANGUE[(langue || "").toLowerCase()] || "txt";
    const nom = nomFichier || `code_${Date.now()}.${ext}`;
    const blob = new Blob([code], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = nom;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
}

function extraireNomFichier(pre) {
    let precedent = pre.previousElementSibling;
    for (let i = 0; i < 2 && precedent; i++) {
        const texte = (precedent.textContent || "").trim();
        const correspondance = texte.match(/fichier\s*:\s*(\S+)/i);
        if (correspondance) return correspondance[1].trim();
        precedent = precedent.previousElementSibling;
    }
    return null;
}

// Empêche l'échappement de Markdown (\() \)) etc.) de manger les antislashs
// des délimiteurs LaTeX avant que MathJax n'ait la moindre chance de les voir.
function escapeHTMLpourMath(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function protegerMathDeMarkdown(texte) {
    const segments = [];
    const proteger = (regex) => (t) => t.replace(regex, (m) => {
        segments.push(escapeHTMLpourMath(m));
        return `@@MATH${segments.length - 1}@@`;
    });
    // D'abord les formules affichées ($$...$$ et \[...\]), puis les formules en ligne
    let protege = proteger(/\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]/g)(texte);
    protege = proteger(/\$[^$\n]+?\$|\\\([\s\S]+?\\\)/g)(protege);
    return { protege, segments };
}

function restaurerMathApresMarkdown(html, segments) {
    return html.replace(/@@MATH(\d+)@@/g, (_, i) => segments[parseInt(i, 10)]);
}

// Transforme la réponse Markdown de l'IA en HTML, avec un encart à part pour
// chaque bloc de code/LaTeX (barre d'outils + Copier + Télécharger), et
// déclenche le rendu MathJax sur le texte normal (hors blocs de code).
function afficherReponseFormatee(container, texte) {
    if (!window.marked) {
        container.textContent = texte;
        return;
    }

    const { protege, segments } = protegerMathDeMarkdown(texte);
    let html = marked.parse(protege);
    html = restaurerMathApresMarkdown(html, segments);
    container.innerHTML = html;

    container.querySelectorAll("pre code").forEach(codeEl => {
        if (window.hljs) hljs.highlightElement(codeEl);

        const langMatch = codeEl.className.match(/language-(\w+)/);
        const langue = langMatch ? langMatch[1] : "texte";
        const code = codeEl.textContent;
        const pre = codeEl.parentElement;
        const nomFichier = extraireNomFichier(pre);

        const bloc = document.createElement("div");
        bloc.className = "code-block";

        const barre = document.createElement("div");
        barre.className = "code-toolbar";

        const spanLang = document.createElement("span");
        spanLang.className = "code-lang";
        spanLang.textContent = nomFichier || langue;

        const actions = document.createElement("div");
        actions.className = "code-actions";

        const copyBtn = document.createElement("button");
        copyBtn.className = "code-btn";
        copyBtn.textContent = "📋 Copier";
        copyBtn.onclick = () => {
            navigator.clipboard.writeText(code);
            copyBtn.textContent = "✅ Copié";
            setTimeout(() => { copyBtn.textContent = "📋 Copier"; }, 1500);
        };

        const dlBtn = document.createElement("button");
        dlBtn.className = "code-btn";
        dlBtn.textContent = "⬇️ Télécharger";
        dlBtn.onclick = () => telechargerCode(code, langue, nomFichier);

        actions.appendChild(copyBtn);
        actions.appendChild(dlBtn);
        barre.appendChild(spanLang);
        barre.appendChild(actions);

        pre.parentElement.insertBefore(bloc, pre);
        bloc.appendChild(barre);
        bloc.appendChild(pre);
    });

    // Rendu des formules mathématiques présentes en dehors des blocs de code
    if (window.MathJax) {
        MathJax.typesetPromise([container]);
    }
}

// ==================== Menu "+" (photo / document) ====================

function toggleMenu() {
    document.getElementById("attach-menu").classList.toggle("show");
}
document.addEventListener("click", (e) => {
    const menu = document.getElementById("attach-menu");
    const btn = document.getElementById("plus-btn");
    if (menu && !menu.contains(e.target) && e.target !== btn) {
        menu.classList.remove("show");
    }
});

function afficherApercu(type) {
    const preview = document.getElementById("file-preview");
    document.getElementById("attach-menu").classList.remove("show");
    preview.innerHTML = "";

    const file = type === 'image'
        ? document.getElementById("image-input").files[0]
        : document.getElementById("doc-input").files[0];
    if (!file) return;

    const wrapper = document.createElement("div");
    wrapper.className = "preview-item";

    if (type === 'image') {
        const img = document.createElement("img");
        img.src = URL.createObjectURL(file);
        img.className = "preview-thumb";
        wrapper.appendChild(img);
    } else {
        const span = document.createElement("span");
        span.textContent = `📎 ${file.name}`;
        wrapper.appendChild(span);
    }

    const removeBtn = document.createElement("button");
    removeBtn.textContent = "✕";
    removeBtn.className = "preview-remove";
    removeBtn.onclick = () => {
        document.getElementById("image-input").value = "";
        document.getElementById("doc-input").value = "";
        preview.innerHTML = "";
    };
    wrapper.appendChild(removeBtn);
    preview.appendChild(wrapper);
}

// ==================== Notification de fin de réponse ====================

const TITRE_ORIGINAL = document.title;
let clignotementTitreInterval = null;

// Demande la permission de notification une seule fois, au chargement.
function demanderPermissionNotification() {
    if ("Notification" in window && Notification.permission === "default") {
        Notification.requestPermission();
    }
}

// Joue un petit bip via l'API Web Audio (aucun fichier son nécessaire,
// fonctionne même en http:// sur le réseau local).
function jouerBip() {
    try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.type = "sine";
        osc.frequency.value = 880;
        gain.gain.setValueAtTime(0.0001, ctx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.15, ctx.currentTime + 0.01);
        gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.3);
        osc.start();
        osc.stop(ctx.currentTime + 0.3);
    } catch (e) {
        // API audio indisponible : on ignore silencieusement.
    }
}

// Fait clignoter le titre de l'onglet jusqu'à ce que la page redevienne active.
function clignoterTitre() {
    if (clignotementTitreInterval) return;
    let visible = true;
    clignotementTitreInterval = setInterval(() => {
        document.title = visible ? "🔔 Réponse prête !" : TITRE_ORIGINAL;
        visible = !visible;
    }, 1000);

    const arreter = () => {
        clearInterval(clignotementTitreInterval);
        clignotementTitreInterval = null;
        document.title = TITRE_ORIGINAL;
        document.removeEventListener("visibilitychange", arreter);
    };
    document.addEventListener("visibilitychange", arreter);
}

// Résumé court (sans Markdown) pour l'aperçu de la notification.
function apercuTexte(texte, longueur = 100) {
    const nettoye = (texte || "").replace(/[#*_`>\[\]]/g, "").replace(/\s+/g, " ").trim();
    return nettoye.length > longueur ? nettoye.slice(0, longueur) + "…" : nettoye;
}

// Appelée juste après l'affichage d'une réponse du Tuteur IA.
function notifierReponsePrete(texteReponse) {
    jouerBip();

    if ("Notification" in window && Notification.permission === "granted") {
        try {
            const notif = new Notification("Tuteur IA a répondu 🧮", {
                body: apercuTexte(texteReponse),
                tag: "tuteur-ia-reponse"
            });
            notif.onclick = () => {
                window.focus();
                notif.close();
            };
        } catch (e) {
            clignoterTitre();
        }
    } else if (document.hidden) {
        // Pas de permission de notification (ou navigateur en http:// sur
        // réseau local, où l'API Notification est parfois bloquée) :
        // on clignote le titre de l'onglet en secours.
        clignoterTitre();
    }
}

// ==================== Envoi des messages ====================

async function envoyerMessage() {
    const input = document.getElementById("user-input");
    const imageInput = document.getElementById("image-input");
    const docInput = document.getElementById("doc-input");
    const chatBox = document.getElementById("chat-box");
    const preview = document.getElementById("file-preview");
    const niveau = document.getElementById("niveau").value;

    const message = input.value.trim();
    const hasImage = imageInput.files.length > 0;
    const hasDoc = docInput.files.length > 0;

    if (!message && !hasImage && !hasDoc) return;

    input.value = "";
    reinitialiserHauteurTextarea();
    preview.innerHTML = "";

    const userDiv = document.createElement("div");
    userDiv.className = "msg user";
    userDiv.innerHTML = `<b>Toi :</b> ${escapeHTML(message) || (hasImage ? "📷 Image envoyée" : "📎 Fichier envoyé")}`;
    chatBox.appendChild(userDiv);
    chatBox.scrollTop = chatBox.scrollHeight;

    const loadingDiv = document.createElement("div");
    loadingDiv.className = "msg agent";
    loadingDiv.id = "loading-msg";
    loadingDiv.innerHTML = "<b>Tuteur IA :</b> <i>Réflexion en cours...</i>";
    chatBox.appendChild(loadingDiv);
    chatBox.scrollTop = chatBox.scrollHeight;

    try {
        let response;
        if (hasImage) {
            const formData = new FormData();
            formData.append("message", message);
            formData.append("image", imageInput.files[0]);
            formData.append("niveau", niveau);
            formData.append("conversation_id", currentConversationId || "");
            response = await fetch("/api/chat-image", { method: "POST", body: formData });
            imageInput.value = "";
        } else if (hasDoc) {
            const formData = new FormData();
            formData.append("message", message);
            formData.append("file", docInput.files[0]);
            formData.append("niveau", niveau);
            formData.append("conversation_id", currentConversationId || "");
            response = await fetch("/api/chat-document", { method: "POST", body: formData });
            docInput.value = "";
        } else {
            response = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: message, niveau: niveau, conversation_id: currentConversationId })
            });
        }

        const data = await response.json();
        if (!response.ok) throw new Error(data.reponse || `Erreur serveur (${response.status})`);

        if (data.conversation_id) {
            currentConversationId = data.conversation_id;
            localStorage.setItem("conversation_id", currentConversationId);
        }

        document.getElementById("loading-msg").remove();

        const agentDiv = document.createElement("div");
        agentDiv.className = "msg agent";
        const label = document.createElement("b");
        label.textContent = "Tuteur IA : ";
        const contenu = document.createElement("div");
        agentDiv.appendChild(label);
        agentDiv.appendChild(contenu);
        chatBox.appendChild(agentDiv);

        afficherReponseFormatee(contenu, data.reponse);
        notifierReponsePrete(data.reponse);

    } catch (error) {
        if (document.getElementById("loading-msg")) {
            document.getElementById("loading-msg").remove();
        }
        const errorDiv = document.createElement("div");
        errorDiv.className = "msg error";
        errorDiv.textContent = "Erreur lors de la connexion à l'Agent IA.";
        chatBox.appendChild(errorDiv);
    }

    chatBox.scrollTop = chatBox.scrollHeight;
}

// ==================== Gestion des conversations (historique) ====================

let currentConversationId = localStorage.getItem("conversation_id");

async function creerNouvelleConversation() {
    const res = await fetch("/api/conversations/new", { method: "POST" });
    const data = await res.json();
    localStorage.setItem("conversation_id", data.id);
    return data.id;
}

async function initConversation() {
    if (!currentConversationId) {
        currentConversationId = await creerNouvelleConversation();
    } else {
        await chargerConversation(currentConversationId, false);
    }
}

async function nouvelleConversation() {
    currentConversationId = await creerNouvelleConversation();
    afficherMessageBienvenue();
    fermerPanneaux();
    chargerListeConversations();
}

function afficherMessageBienvenue() {
    const langue = localStorage.getItem("langue") || "fr";
    const texte = TRADUCTIONS[langue].message_bienvenue;
    const label = TRADUCTIONS[langue].tuteur_ia;
    document.getElementById("chat-box").innerHTML =
        `<div class="msg agent"><b>${label}</b> ${texte}</div>`;
}

async function chargerConversation(id, fermer = true) {
    try {
        const res = await fetch(`/api/conversations/${id}`);
        if (!res.ok) {
            currentConversationId = await creerNouvelleConversation();
            afficherMessageBienvenue();
            return;
        }
        const data = await res.json();
        currentConversationId = id;
        localStorage.setItem("conversation_id", id);

        const chatBox = document.getElementById("chat-box");
        chatBox.innerHTML = "";

        if (!data.messages || data.messages.length === 0) {
            afficherMessageBienvenue();
        } else {
            data.messages.forEach(m => {
                const div = document.createElement("div");
                div.className = `msg ${m.role === 'user' ? 'user' : 'agent'}`;
                if (m.role === 'user') {
                    div.innerHTML = `<b>Toi :</b> ${escapeHTML(m.contenu)}`;
                } else {
                    const label = document.createElement("b");
                    label.textContent = "Tuteur IA : ";
                    const contenu = document.createElement("div");
                    div.appendChild(label);
                    div.appendChild(contenu);
                    afficherReponseFormatee(contenu, m.contenu);
                }
                chatBox.appendChild(div);
            });
        }
        chatBox.scrollTop = chatBox.scrollHeight;
        if (fermer) fermerPanneaux();
    } catch (e) {
        console.error(e);
    }
}

async function chargerListeConversations() {
    const liste = document.getElementById("conversations-list");
    liste.innerHTML = `<p class="conv-empty">Chargement...</p>`;
    try {
        const res = await fetch("/api/conversations");
        const conversations = await res.json();
        if (conversations.length === 0) {
            liste.innerHTML = `<p class="conv-empty">Aucune discussion pour l'instant.</p>`;
            return;
        }
        liste.innerHTML = "";
        conversations.forEach(c => {
            const item = document.createElement("div");
            item.className = "conv-item" + (c.id === currentConversationId ? " active" : "");
            const date = new Date(c.date);
            const dateStr = isNaN(date) ? "" : date.toLocaleDateString("fr-FR", { day: "2-digit", month: "short" });
            item.innerHTML = `
                <div class="conv-info">
                    <div class="conv-titre">${escapeHTML(c.titre)}</div>
                    <div class="conv-apercu">${escapeHTML(c.apercu)}</div>
                    <div class="conv-date">${dateStr}</div>
                </div>
                <button class="conv-delete" title="Supprimer">🗑️</button>
            `;
            item.querySelector(".conv-info").addEventListener("click", () => chargerConversation(c.id));
            item.querySelector(".conv-delete").addEventListener("click", (e) => supprimerConversation(e, c.id));
            liste.appendChild(item);
        });
    } catch (e) {
        liste.innerHTML = `<p class="conv-empty">Impossible de charger l'historique.</p>`;
    }
}

async function supprimerConversation(event, id) {
    event.stopPropagation();
    if (!confirm("Supprimer cette discussion ?")) return;
    await fetch(`/api/conversations/${id}`, { method: "DELETE" });
    if (id === currentConversationId) {
        await nouvelleConversation();
        return;
    }
    chargerListeConversations();
}

// ==================== Panneaux latéraux ====================

function ouvrirHistorique() {
    document.getElementById("history-panel").classList.add("open");
    document.getElementById("settings-panel").classList.remove("open");
    document.getElementById("overlay").classList.add("show");
    chargerListeConversations();
}

function ouvrirReglages() {
    document.getElementById("settings-panel").classList.add("open");
    document.getElementById("history-panel").classList.remove("open");
    document.getElementById("overlay").classList.add("show");
}

function fermerPanneaux() {
    document.getElementById("history-panel").classList.remove("open");
    document.getElementById("settings-panel").classList.remove("open");
    document.getElementById("overlay").classList.remove("show");
}

// ==================== Réglages : langue / police / couleur ====================

const TRADUCTIONS = {
    fr: {
        bienvenue: "Bienvenue Anbid",
        message_bienvenue: "Bonjour Anbid ! Pose-moi tes questions de maths ou envoie une photo d'exercice.",
        historique: "Historique",
        nouvelle_discussion: "Nouvelle discussion",
        reglages: "Réglages",
        langue: "Langue de l'interface",
        police: "Police de caractères",
        couleur_fond: "Couleur de fond",
        envoyer: "🛩️",
        tuteur_ia: "Tuteur IA :"
    },
    en: {
        bienvenue: "Welcome Anbid",
        message_bienvenue: "Hi Anbid! Ask me a math question or send a photo of an exercise.",
        historique: "History",
        nouvelle_discussion: "New chat",
        reglages: "Settings",
        langue: "Interface language",
        police: "Font",
        couleur_fond: "Background color",
        envoyer: "🛩️",
        tuteur_ia: "AI Tutor:"
    }
};

function changerLangue(langue) {
    localStorage.setItem("langue", langue);
    document.querySelectorAll("[data-i18n]").forEach(el => {
        const cle = el.getAttribute("data-i18n");
        if (TRADUCTIONS[langue] && TRADUCTIONS[langue][cle]) {
            el.textContent = TRADUCTIONS[langue][cle];
        }
    });
    document.getElementById("user-input").placeholder =
        langue === "en" ? "Ask a question or paste your code..." : "Pose une question ou colle ton code...";
}

function changerPolice(police) {
    localStorage.setItem("police", police);
    document.body.classList.remove("font-system", "font-serif", "font-mono", "font-rounded");
    document.body.classList.add(`font-${police}`);
}

function changerFond(couleurFond, couleurBulle) {
    localStorage.setItem("couleur_fond", couleurFond);
    localStorage.setItem("couleur_bulle", couleurBulle || couleurFond);
    document.documentElement.style.setProperty("--bg-color", couleurFond);
    document.documentElement.style.setProperty("--bulle-color", couleurBulle || couleurFond);
}

function appliquerPreferences() {
    const langue = localStorage.getItem("langue") || "fr";
    const police = localStorage.getItem("police") || "system";
    const fond = localStorage.getItem("couleur_fond");
    const bulle = localStorage.getItem("couleur_bulle");

    document.getElementById("langue-select").value = langue;
    document.getElementById("police-select").value = police;
    changerLangue(langue);
    changerPolice(police);
    if (fond) changerFond(fond, bulle);
}

// ==================== Initialisation ====================

document.addEventListener("DOMContentLoaded", () => {
    appliquerPreferences();
    initConversation();
    demanderPermissionNotification();
});
