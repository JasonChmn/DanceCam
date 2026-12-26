"""Langue de l'interface. Les textes du code sont en français et servent de clé : tr("Réglages")
renvoie le texte dans la langue courante. Texte absent de EN : affiché en français.
Texte à trous : tr("{n} bras levé(s)", n=3)."""

LANGS = ("fr", "en")
_lang = "fr"

EN = {
    # --- menu : imports
    "démarrage": "starting",
    "téléchargement": "downloading",
    "recherche de la partie dansée": "finding the dance section",
    "conversion": "converting",
    "analyse des poses {p} %": "analysing poses {p}%",
    "déjà présente": "already in library",
    "Imports terminés : {ok} ajoutée(s), {skip} déjà présente(s), {rej} rejetée(s) (coach mal détecté), {fail} échec(s)":
        "Imports done: {ok} added, {skip} already in library, {rej} rejected (coach poorly detected), {fail} failed",
    # --- menu : réglages
    "Réglages": "Settings",
    "Synchro écran (vsync)": "Screen sync (vsync)",
    "images régulières, sans saccade": "even frame pacing, no stutter",
    "Images par seconde": "Frames per second",
    "60 : défilement plus doux (un peu plus de CPU)": "60: smoother scrolling (slightly more CPU)",
    "Pictos des mouvements à venir": "Upcoming move pictograms",
    "aussi la touche P en jeu": "also the P key in game",
    "Durée des highlights": "Highlight length",
    "meilleur et pire passage, en fin de partie": "best and worst moments, at the end of the game",
    "Qualité de détection": "Detection quality",
    "auto : selon la machine · bas : PC sans carte NVIDIA ou petit GPU":
        "auto: depends on the machine · low: PC without an NVIDIA card, or small GPU",
    "Oui": "Yes",
    "Non": "No",
    "haut": "high",
    "moyen": "medium",
    "bas": "low",
    "modèle imposé (--model)": "forced model (--model)",
    "auto (mesure…)": "auto (measuring…)",
    "↑/↓ choisir · Entrée changer · Échap fermer": "↑/↓ select · Enter change · Esc close",
    # --- menu : liste
    "Caméra": "Camera",
    "C : changer": "C: change",
    "Aucune image": "No image",
    "Joueurs": "Players",
    "Caméra indisponible : choisis-en une autre (C)": "Camera unavailable: pick another one (C)",
    "Partie impossible : {err}": "Could not start the game: {err}",
    "Chanson supprimée": "Song deleted",
    "Presse-papiers inaccessible": "Clipboard unavailable",
    "{n} lien(s) ajouté(s) à la file d'import": "{n} link(s) added to the import queue",
    "Aucun lien valide": "No valid link",
    "Aucune chanson : appuie sur A pour en ajouter (lien YouTube, liste ou playlist)":
        "No songs yet: press A to add some (YouTube link, list or playlist)",
    "Aucun résultat": "No results",
    "{n} coachs": "{n} coaches",
    "détection {p}": "detection {p}",
    "coupe à vérifier": "check start/end",
    "jamais jouée": "never played",
    "+ Ajouter des chansons (A)": "+ Add songs (A)",
    "Entrée jouer · ↑/↓ choisir · 1-4 joueurs, 5 groupe · C caméra · R réglages · L langue · Suppr supprimer · "
    "Ctrl+F rechercher · F11 plein écran · Échap quitter":
        "Enter play · ↑/↓ select · 1-4 players, 5 group · C camera · R settings · L language · Del delete · "
        "Ctrl+F search · F11 full screen · Esc quit",
    "Entrée jouer · 1-4 joueurs, 5 groupe · C caméra · R réglages · L langue · Suppr · Ctrl+F · F11 · Échap":
        "Enter play · 1-4 players, 5 group · C camera · R settings · L language · Del · Ctrl+F · F11 · Esc",
    "Entrée jouer · 1-5 joueurs · R réglages · Échap quitter": "Enter play · 1-5 players · R settings · Esc quit",
    "Supprimer « {title} » ?": "Delete “{title}”?",
    "Entrée : oui · autre touche : non": "Enter: yes · any other key: no",
    "Rechercher…  (Ctrl+F)": "Search…  (Ctrl+F)",
    "(vide)": "(empty)",
    "Colle un ou plusieurs liens YouTube (Ctrl+V)": "Paste one or more YouTube links (Ctrl+V)",
    "{n} lien(s) détecté(s)": "{n} link(s) found",
    ", dont {n} playlist(s)": ", including {n} playlist(s)",
    " · les chansons déjà importées seront sautées": " · songs already imported will be skipped",
    "Entrée : importer · Échap : annuler": "Enter: import · Esc: cancel",
    # --- avant la partie
    "Démarrage de la caméra et du modèle…": "Starting the camera and the model…",
    "Chargement de la chanson…": "Loading the song…",
    "Placez-vous côte à côte, corps entier visible (pieds compris) — {full}/{n} joueur(s)":
        "Stand side by side, whole body visible (feet included) — {full}/{n} player(s)",
    "← / → : changer de coach": "← / →: change coach",
    "Restez à peu près à votre place !": "Stay roughly where you are!",
    "Caméra perdue : vérifie le câble (reconnexion automatique)": "Camera lost: check the cable (reconnects automatically)",
    # --- mode groupe
    "Refaire (R)": "Retake (R)",
    "Même coach (T)": "Same coach (T)",
    "Commencer (Entrée)": "Start (Enter)",
    "Groupe (jusqu'à {n}) : placez-vous face à la caméra, en 2-3 rangées si besoin":
        "Group (up to {n}): face the camera, in 2-3 rows if needed",
    "Lancer le comptage (Entrée)": "Start the count (Enter)",
    "Levez les bras !": "Raise your arms!",
    "{n} bras levé(s)": "{n} with arms raised",
    "{n} joueur(s) · clic : changer de coach · clic droit : retirer / ajouter · ← / → : décaler":
        "{n} player(s) · click: change coach · right click: remove / add · ← / →: shift",
    "Tous": "All",
    "ÉQUIPE": "TEAM",
    "COMBO D'ÉQUIPE x{n}": "TEAM COMBO x{n}",
    "BRAVO L'ÉQUIPE !": "WELL DONE, TEAM!",
    "{n} combo(s) d'équipe · meilleur x{best}": "{n} team combo(s) · best x{best}",
    "Le plus synchro": "Most in sync",
    "Roi du combo": "Combo champion",
    "Machine à PERFECT": "PERFECT machine",
    "{title} : ": "{title}: ",
    # --- en jeu, pause
    "arrive dans {s} s": "back in {s} s",
    "arrive !": "coming!",
    "en attente du coach…": "waiting for coach…",
    "Reprendre": "Resume",
    "Recommencer": "Restart",
    "Retour au menu": "Back to menu",
    "↑ / ↓ choisir · Entrée valider · Échap reprendre": "↑ / ↓ select · Enter confirm · Esc resume",
    # --- résultats, highlights
    "RÉSULTATS": "RESULTS",
    "Nouveau record !": "New record!",
    "meilleur combo x{n}": "best combo x{n}",
    "Entrée : retour": "Enter: back",
    "Entrée : highlights · Échap : menu": "Enter: highlights · Esc: menu",
    "Voir les highlights": "Watch highlights",
    "Meilleur moment": "Best moment",
    "Pire moment": "Worst moment",
    "partie trop courte": "game too short",
    "{label} en moyenne": "{label} on average",
    "Enregistrer": "Save",
    "Enregistrement…": "Saving…",
    "Enregistré !": "Saved!",
    "Échec": "Failed",
    "Enregistrer la partie entière": "Save the whole game",
    "Espace : rejouer · clic sur une vidéo : la revoir · Entrée / Échap : menu":
        "Space: replay · click a video: watch it again · Enter / Esc: menu",
    "Enregistrement de la vidéo…": "Saving the video…",
}


def set_lang(lang):
    global _lang
    _lang = lang if lang in LANGS else "fr"


def lang():
    return _lang


def tr(s, **kw):
    if _lang == "en":
        s = EN.get(s, s)
    return s.format(**kw) if kw else s
