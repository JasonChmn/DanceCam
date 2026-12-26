**English** | [Français](README.fr.md)

# WebcamDance

![WebcamDance: the coach on the left, the player on the right with their skeleton and judgements](docs/demo.gif)

<sub>Dance video: [RDNE Stock project (Pexels)](https://www.pexels.com/video/woman-dancing-on-the-sidewalk-8929211/)</sub>

```
.venv/bin/python -m webcamdance              # start the game (--fullscreen for full screen)
```

<table>
  <tr>
    <th width="50%">🕺 1 to 4 players: one window each</th>
    <th width="50%">🎉 5 to 8 players: team mode</th>
  </tr>
  <tr>
    <td><img src="docs/interface_4_players.png" alt="Four players, each with their own window, score and combo"></td>
    <td><img src="docs/interface_group.png" alt="Six players with a shared team score"></td>
  </tr>
</table>

<sub>Players are demo mannequins in these two screenshots; in the game, you see yourselves through the webcam.</sub>

A webcam dance game for 1 to 4 players (or a group of up to 8), with no controller or sensor: you dance in
front of the screen, copying the dancer(s) in a video, and the game scores every move.

Any choreography video can become a playable song: K-pop dance practice, music video, tutorial, dance
class… All it takes is a link (YouTube video or playlist):
- **Import**: download, automatic detection of where the dance starts and ends, identification of the
  "coach" dancers (1 to 4), offline frame-by-frame extraction of their skeletons with YOLO-pose, and
  cropping of the video around the coaches.
- **In game**: the webcam is analysed in real time (YOLO-pose on GPU). Each player is tracked, matched to a
  coach, then compared to them by limb orientation, with some timing tolerance and more weight on the limbs
  that are moving. Every move is judged from PERFECT to MISS.

No videos are provided with the project: everyone imports their own.

The game is available in French and English: click a flag at the top of the menu, or press L.

```
cd ~/Documents/perso/danceCam/webcamdance

.venv/bin/python -m webcamdance                                        # start the game (--fullscreen)
.venv/bin/python -m webcamdance.import_list liste_chansons_link.txt     # import the list (3 in parallel, 1 if GPU < 8 GB; --jobs N)
.venv/bin/python -m webcamdance.import_list --retry-failed             # retry failed imports
.venv/bin/python -m webcamdance.import_song "https://www.youtube.com/watch?v=..."   # import one video
```
Windows: `.venv\Scripts\python` instead of `.venv/bin/python`.

## Installation (Python 3.11)
```
python -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
```

## Windows
1. Up-to-date NVIDIA driver.
2. Copy the project folder (without `.venv/`), including `songs/` to keep imported songs
   (exFAT USB stick or Syncthing; `songs/_cache` is not needed).
3. Double-click `installer.bat`: it installs uv, Python 3.11, CUDA PyTorch and the dependencies, checks the
   GPU, creates the WebcamDance desktop shortcut and offers to run the webcam / GPU diagnostics.
4. Play: `jouer.bat` or the shortcut.

Without an NVIDIA card, installation continues (after confirmation) with the CPU build of PyTorch: detection
quality adapts (medium or low) and imports are slow (better: import on a PC that has one and copy `songs/`).

With 6 GB of VRAM, `import_list` runs 1 import at a time by default. TensorRT: export the `.engine` on the
machine used to play (it is tied to the GPU), after `pip install tensorrt`.

---
---

## More details

Webcam dance game, 1–4 players, group mode 5-8. Target: Windows + RTX 3060 6 GB (developed and tested on Linux).
ffmpeg is provided by `imageio-ffmpeg` (nothing to install). Torch: `cu124` is enough except on RTX 50xx GPUs.

### Playing
```
python -m webcamdance --fullscreen         # or F11 in game; --window 1920x1080, --fps 60
```
Menu: ↑/↓ select · Enter play · 1-4 players, 5 group · A add (paste one or more links / a playlist,
Ctrl+V) · L language · Del delete · Esc quit.
In game: Space or Esc pause (Resume · Restart · Back to menu; also when the window loses focus) ·
S coach skeletons · P pictograms · ←/→ change coach (calibration).
End of game: Enter = highlights, the best and worst passages (length adjustable 5-10 s, R menu) replayed with
the music; each one, or the whole game, can be saved as MP4 in `clips/` (game screen on top, camera with
judgements below, music). Nothing is kept unless you click "Save".

### Importing
`import_list`: already imported songs are skipped, the list is consumed as it goes, log in `logs/`,
failures in `logs/import_echecs.txt`. Options: `--jobs N` (simultaneous imports, 3 by default),
`--max-downloads N` (simultaneous YouTube downloads, 2 by default), `--keep-list`,
`--cookies-from-browser firefox` (if YouTube's anti-bot check blocks you).
```
python -m webcamdance.import_song URL1 URL2 ...                                   # batch (already imported songs skipped)
python -m webcamdance.import_song --links-file liens.txt                          # one link per line
python -m webcamdance.import_song --playlist "https://www.youtube.com/playlist?list=..."
```
`import_song` options: `--start/--end` (dance boundaries), `--no-trim`, `--coaches N`, `--keep-source`.
Storage: video cropped to the band containing the coaches, 720p H.264 (~30–40 MB per song).

### Tools
- `tools/set_band.py songs/X --band Y0 Y1 --preview`: tighten the displayed band.
- `tools/debug_overlay.py songs/X`: check video with coach skeletons.
- `tools/diag_webcam.py`, `tools/diag_inference.py`, `tools/diag_av.py`: per-component diagnostics.
- `tools/bot_play.py songs/X [--players N --isolate --still --cam-song songs/Y]`: game played by a bot (the
  "webcam" replays the video), to test without dancing.
- `tools/analyze_log.py logs/<game>.jsonl`: fps, latency, scores and timing offsets per move.
- `tools/qa_soak.py [--rounds 2] [--window 1920x1080]`: "party" soak test (~8 min, bot, hands-off): chains
  solo / 2-4 players / group with pause, restart and quit; measures smoothness, inference and memory leaks.
  Run it on the machine used to play; report in `logs/qa_<date>/`.

### Settings (webcamdance/config.py)
- Detection quality (R menu): `auto` benchmarks the machine when the model loads and picks high
  (yolo26s, 640), medium (yolo26n, 640) or low (yolo26n, 480, 30 fps display). `--model` bypasses it.
- `cam_latency` / `--latency-ms`: if judgements feel late/early.
- `judgements`: thresholds calibrated on the bot (perfect imitation ≈ 94% PERFECT, wrong dance ≈ 74% MISS).
- TensorRT: `yolo export model=yolo26s-pose.pt format=engine half=True dynamic=True imgsz=960` then
  `--model yolo26s-pose.engine`. `dynamic=True` is mandatory: the game uses 640, and 960 in group mode
  (a fixed-size `.engine` rejects the other size; `imgsz` = maximum size).

### Tests
```
python -m pytest tests
```

---

[Game page: how it works](https://jasonchmn.github.io/webcamdance/)
