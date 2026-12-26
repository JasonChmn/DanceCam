[English](README.md) | **Français**

# WebcamDance

![WebcamDance : la danseuse à gauche, le joueur à droite avec son squelette et ses jugements](docs/demo.gif)

<sub>Vidéo de danse : [RDNE Stock project (Pexels)](https://www.pexels.com/video/woman-dancing-on-the-sidewalk-8929211/)</sub>

```
.venv/bin/python -m webcamdance              # lancer le jeu (--fullscreen pour le plein écran)
```

<table>
  <tr>
    <th width="50%">🕺 1 à 4 joueurs : une fenêtre chacun</th>
    <th width="50%">🎉 5 à 8 joueurs : mode équipe</th>
  </tr>
  <tr>
    <td><img src="docs/interface_4_players.png" alt="Quatre joueurs, chacun avec sa fenêtre, son score et son combo"></td>
    <td><img src="docs/interface_group.png" alt="Six joueurs avec un score d'équipe commun"></td>
  </tr>
</table>

<sub>Sur ces deux captures, les joueurs sont des mannequins de démo ; en jeu, on se voit à la webcam.</sub>

Jeu de danse à la webcam, de 1 à 4 joueurs (ou en groupe jusqu'à 8), sans manette ni capteur : on danse face à l'écran en imitant
le ou les danseurs d'une vidéo, et le jeu note chaque mouvement.

N'importe quelle vidéo de chorégraphie peut devenir une chanson jouable : dance practice K-pop, clip,
tutoriel, cours de danse… Il suffit d'un lien (vidéo ou playlist YouTube) :
- **Import** : téléchargement, détection automatique du début et de la fin de la danse, repérage des
  danseurs « coachs » (1 à 4) et extraction hors ligne de leur squelette image par image avec YOLO-pose,
  recadrage de la vidéo sur les coachs.
- **En jeu** : la webcam est analysée en temps réel (YOLO-pose sur GPU), chaque joueur est suivi et associé
  à un coach, puis comparé à lui par l'orientation des membres, avec une tolérance de décalage et un poids
  plus fort sur les membres en mouvement. Chaque mouvement est jugé de PERFECT à MISS.

Aucune vidéo n'est fournie avec le projet : chacun importe les siennes.

Le jeu est disponible en français et en anglais : clic sur un drapeau en haut du menu, ou touche L.

```
cd ~/Documents/perso/danceCam/webcamdance

.venv/bin/python -m webcamdance                                        # lancer le jeu (--fullscreen)
.venv/bin/python -m webcamdance.import_list liste_chansons_link.txt     # importer la liste (3 en parallèle, 1 si GPU < 8 Go ; --jobs N)
.venv/bin/python -m webcamdance.import_list --retry-failed             # retenter les échecs
.venv/bin/python -m webcamdance.import_song "https://www.youtube.com/watch?v=..."   # importer une vidéo
```
Windows : `.venv\Scripts\python` au lieu de `.venv/bin/python`.

## Installation (Python 3.11)
```
python -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
```

## Windows
1. Pilote NVIDIA à jour.
2. Copier le dossier du projet (sans `.venv/`), avec `songs/` pour garder les chansons importées
   (clé USB exFAT ou Syncthing ; `songs/_cache` inutile).
3. Double-cliquer `installer.bat` : installe uv, Python 3.11, PyTorch CUDA et les dépendances, vérifie le
   GPU, crée le raccourci WebcamDance sur le Bureau, propose les diagnostics webcam / GPU.
4. Jouer : `jouer.bat` ou le raccourci.

Sans carte NVIDIA, l'installation continue (après confirmation) avec PyTorch pour processeur : la
qualité de détection s'adapte (moyenne ou basse), les imports sont lents (mieux : importer sur un PC
équipé et copier `songs/`).

Sur 6 Go de VRAM, `import_list` fait 1 import à la fois par défaut. TensorRT : exporter le `.engine` sur
la machine qui joue (lié au GPU), après `pip install tensorrt`.

---
---

## Plus de détails

Jeu de danse webcam, 1–4 joueurs, mode groupe 5-8. Cible : Windows + RTX 3060 6 Go (développé et testé sous Linux).
ffmpeg est fourni par `imageio-ffmpeg` (rien à installer). Torch : `cu124` suffit hors GPU RTX 50xx.

### Jouer
```
python -m webcamdance --fullscreen         # ou F11 en jeu ; --window 1920x1080, --fps 60
```
Menu : ↑/↓ choisir · Entrée jouer · 1-4 joueurs, 5 groupe · A ajouter (coller un ou plusieurs liens / une
playlist, Ctrl+V) · L langue · Suppr supprimer · Échap quitter.
En jeu : Espace ou Échap pause (Reprendre · Recommencer · Retour au menu ; aussi si on quitte la fenêtre) ·
S squelettes coach · P pictos · ←/→ changer de coach (calibration).
Fin de partie : Entrée = highlights, le meilleur et le pire passage (durée réglable 5-10 s, menu R) rejoués
avec la musique ; chacun, ou la partie entière, s'enregistre en MP4 dans `clips/` (écran de jeu en haut,
caméra avec les jugements en bas, musique). Rien n'est gardé sans clic sur « Enregistrer ».

### Importer
`import_list` : déjà importées sautées, liste consommée au fur et à mesure, journal dans `logs/`,
échecs dans `logs/import_echecs.txt`. Options : `--jobs N` (imports simultanés, 3 par défaut),
`--max-downloads N` (téléchargements YouTube simultanés, 2 par défaut), `--keep-list`,
`--cookies-from-browser firefox` (si YouTube bloque, anti-robot).
```
python -m webcamdance.import_song URL1 URL2 ...                                   # lot (déjà importées sautées)
python -m webcamdance.import_song --links-file liens.txt                          # un lien par ligne
python -m webcamdance.import_song --playlist "https://www.youtube.com/playlist?list=..."
```
Options `import_song` : `--start/--end` (bornes de la danse), `--no-trim`, `--coaches N`, `--keep-source`.
Stockage : vidéo recadrée sur le bandeau des coachs, 720p H.264 (~30–40 Mo par chanson).

### Outils
- `tools/set_band.py songs/X --band Y0 Y1 --preview` : resserrer le bandeau affiché.
- `tools/debug_overlay.py songs/X` : vidéo de contrôle avec squelettes coachs.
- `tools/diag_webcam.py`, `tools/diag_inference.py`, `tools/diag_av.py` : diagnostics par brique.
- `tools/bot_play.py songs/X [--players N --isolate --still --cam-song songs/Y]` : partie jouée par un
  bot (la « webcam » rejoue la vidéo), pour tester sans danser.
- `tools/analyze_log.py logs/<partie>.jsonl` : fps, latence, scores et décalages par move.
- `tools/qa_soak.py [--rounds 2] [--window 1920x1080]` : banc « soirée » (~8 min, bot, rien à faire) :
  enchaîne solo / 2-4 joueurs / groupe avec pause, Recommencer, abandon ; mesure fluidité, inférence,
  fuites mémoire. À lancer sur la machine qui joue ; rapport dans `logs/qa_<date>/`.

### Réglages (webcamdance/config.py)
- Qualité de détection (menu R) : `auto` mesure la machine au chargement du modèle et choisit haut
  (yolo26s, 640), moyen (yolo26n, 640) ou bas (yolo26n, 480, affichage 30 i/s). `--model` l'ignore.
- `cam_latency` / `--latency-ms` : si les jugements semblent en retard/avance.
- `judgements` : seuils calés sur le bot (imitation parfaite ≈ 94 % PERFECT, danse fausse ≈ 74 % MISS).
- TensorRT : `yolo export model=yolo26s-pose.pt format=engine half=True dynamic=True imgsz=960` puis
  `--model yolo26s-pose.engine`. `dynamic=True` obligatoire : le jeu utilise 640, et 960 en mode groupe
  (un `.engine` à taille fixe refuse l'autre taille ; `imgsz` = taille maximale).

### Tests
```
python -m pytest tests
```

---

[Page du jeu : comment ça marche (en anglais)](https://jasonchmn.github.io/webcamdance/)
