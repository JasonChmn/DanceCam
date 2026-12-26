"""Highlights de fin de partie : la caméra et le haut de l'écran de jeu (chorégraphie, étiquettes
des coachs, pictos) sont enregistrés pendant la partie (fichiers temporaires), puis on montre le
meilleur et le pire passage (fenêtre glissante sur les notes des moves), avec la musique. Chaque
passage, ou la partie entière, peut être gardé en MP4 compact dans clips/ : écran de jeu en haut,
caméra avec squelettes et jugements des joueurs en bas, musique. Les vidéos temporaires sont effacées à la
fin de la partie dans tous les cas."""
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pygame

from . import hud
from .i18n import tr
from .media import ffmpeg_exe
from .skeleton import EDGES

REC_W = 960                 # largeur de l'enregistrement (16:9 -> 960x540)
SHOW, FADE = 0.6, 0.3       # durée d'affichage d'un jugement incrusté, puis fondu (s)
SKEL_ALPHA = 110            # opacité du squelette des joueurs (0-255)
SCR_FPS = 30                # cadence de capture de l'écran de jeu


def tmp_dir(song):
    return Path(song).parent.parent / "clips" / ".tmp"


def clean_tmp(song):
    """Restes d'une partie précédente (plantage, fermeture brutale) : effacés."""
    for f in tmp_dir(song).glob("*"):
        try:
            f.unlink()
        except OSError:
            pass


class Recorder(threading.Thread):
    """Enregistre chaque nouvelle image caméra (960 px de large, MPEG-4) dans un fichier temporaire.
    Lit cam.latest() en continu : ne touche pas au thread caméra ni à la boucle de jeu.
    Écrit aussi les captures du haut de l'écran déposées par la boucle de jeu (add_screen)."""

    def __init__(self, cam, song):
        super().__init__(daemon=True, name="recorder")
        self.cam = cam
        d = tmp_dir(song)
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"partie_{os.getpid()}_{int(time.time())}.mp4"
        self.size = (REC_W, int(round(REC_W * cam.h / cam.w / 2)) * 2)
        self.scale = REC_W / cam.w          # px caméra -> px enregistrement
        self.tcap = []                      # horodatage de capture de chaque image écrite
        self.marks = ([], [])               # (perf_counter, temps chanson) relevés par la boucle de jeu
        self.heads = []                     # (temps chanson, [(x, y) haut de tête | None] par joueur)
        self.poses = []                     # squelettes (px enregistrement) aux mêmes instants que heads
        self.savers = []                    # threads d'export en cours
        self.readers = []                   # lecteurs ouverts sur le fichier (fermés avant de l'effacer)
        self.scr_path = self.path.with_name(self.path.stem + "_ecran.mp4")
        self.scr_size = None                # taille d'enregistrement de l'écran (fixée à la 1re capture)
        self.scr_t = []                     # temps chanson de chaque capture d'écran écrite
        self._scr_q = queue.Queue(maxsize=4)
        self._scr_next = -1e9
        self._scr_writer = None
        self._scr_off = False
        self._halt = False
        self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), 30, self.size)
        if not self._writer.isOpened():
            raise RuntimeError(f"écriture vidéo impossible ({self.path})")

    def run(self):
        last = None
        try:
            while not self._halt:
                self._write_screens()
                fid, f, t = self.cam.latest()
                if fid == last or f is None:
                    time.sleep(0.004)
                    continue
                last = fid
                self._writer.write(cv2.resize(f, self.size, interpolation=cv2.INTER_AREA))
                self.tcap.append(t)
            self._write_screens()
        except Exception as e:      # disque plein… : pas de highlights, la partie continue
            print(f"[highlights] enregistrement interrompu : {e}")
        finally:
            self._writer.release()
            if self._scr_writer is not None:
                self._scr_writer.release()

    def add_screen(self, surf, rect, t):
        """Appelé par la boucle de jeu : copie la zone rect de l'écran (au plus SCR_FPS fois par seconde
        de chanson). Seule la copie brute se fait ici ; réduction et écriture dans le thread."""
        if self._scr_off or t < self._scr_next or self._scr_q.full():
            return
        r = rect.clip(surf.get_rect())
        if r.w < 16 or r.h < 16:
            return
        self._scr_next = t + 1 / SCR_FPS - 0.002
        self._scr_q.put_nowait((t, r.size, pygame.image.tobytes(surf.subsurface(r), "RGB")))

    def _write_screens(self):
        while not self._scr_off:
            try:
                t, (w, h), buf = self._scr_q.get_nowait()
            except queue.Empty:
                return
            try:
                if self._scr_writer is None:
                    self.scr_size = (REC_W, int(round(REC_W * h / w / 2)) * 2)
                    self._scr_writer = cv2.VideoWriter(str(self.scr_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                       SCR_FPS, self.scr_size)
                    if not self._scr_writer.isOpened():
                        raise RuntimeError(f"écriture vidéo impossible ({self.scr_path})")
                img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                img = cv2.resize(img, self.scr_size, interpolation=cv2.INTER_AREA)
                self._scr_writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                self.scr_t.append(t)
            except Exception as e:  # sans écran de jeu, l'export garde la caméra seule
                print(f"[highlights] capture de l'écran interrompue : {e}")
                self._scr_off = True

    def stop(self):
        self._halt = True

    def mark(self, now, t):
        self.marks[0].append(now)
        self.marks[1].append(t)

    def add_heads(self, ts, poses, thr):
        hs = []
        for kp in poses:
            ok = None if kp is None else kp[:, 2] >= thr
            hs.append(None if ok is None or not ok.any() else
                      (float(np.median(kp[ok, 0])) * self.scale, float(kp[ok, 1].min()) * self.scale))
        self.heads.append((ts, hs))
        self.poses.append([None if kp is None else kp * np.array([self.scale, self.scale, 1.0], np.float32)
                           for kp in poses])

    def discard(self, disp=None):
        """Attend les enregistrements en cours puis efface la vidéo temporaire."""
        self.stop()
        if self.is_alive():
            self.join(timeout=3)
        if any(s.is_alive() for s in self.savers) and disp is not None:
            disp.message(tr("Enregistrement de la vidéo…"))
        while any(s.is_alive() for s in self.savers):
            pygame.event.pump()             # fenêtre toujours réactive (sinon « ne répond pas »)
            time.sleep(0.05)
        for r in self.readers:              # Windows : un fichier ouvert ne peut pas être effacé
            r.close()
        for f in (self.path, self.scr_path):
            try:
                f.unlink(missing_ok=True)
            except OSError as e:            # effacé au début de la prochaine partie
                print(f"[highlights] vidéo temporaire non effacée : {e}")


def _label(cfg, s):
    return next(j[1] for j in cfg.judgements if s >= j[0])


def pick_windows(scores, cfg, seconds, t_min, t_max):
    """Fenêtre glissante (pas = 1 move) sur la note moyenne des joueurs à chaque move.
    -> [meilleure, pire] (dicts a, b, mean, label ; la pire peut manquer) ou [] si trop peu de données."""
    p = cfg.move_period
    n = len(scores)
    M = max((h["move"] for sc in scores for h in sc.history), default=-1) + 1
    vals = np.full((M, n), np.nan)
    for i, sc in enumerate(scores):
        for h in sc.history:
            if h["score"] is not None:
                vals[h["move"], i] = h["score"]
    cnt = np.isfinite(vals).sum(1)
    # move retenu si au moins la moitié des joueurs y ont été jugés (sinon : quelqu'un hors champ)
    team = np.where(cnt >= max(1, (n + 1) // 2), np.nansum(vals, 1) / np.maximum(cnt, 1), np.nan)
    k = max(1, int(round(seconds / p)))
    judged = np.flatnonzero(np.isfinite(team))
    if not len(judged):
        return []
    # début de danse écarté (joueurs encore en place) ; délai réduit si la partie est trop courte
    for skip in (cfg.highlight_skip_start, cfg.highlight_skip_start / 2, 0.0):
        start = max(t_min, judged[0] * p + skip)
        wins = []
        for w in range(0, M - k + 1):
            seg = team[w:w + k]
            a, b = w * p, (w + k) * p
            if np.isfinite(seg).mean() >= 0.7 and a >= start - 1e-9 and b <= t_max:
                wins.append((float(np.nanmean(seg)), w))
        if wins:
            break
    if not wins:
        return []
    best = max(wins)
    out = [best]
    rest = [x for x in wins if abs(x[1] - best[1]) >= k]
    if rest:
        out.append(min(rest))
    res = []
    for m, w in out:
        res.append({"a": w * p, "b": (w + k) * p, "mean": m, "label": _label(cfg, m)})
    return res


class Highlights:
    """Après la partie : passages retenus, lecture synchronisée avec la musique, export MP4."""

    def __init__(self, rec, scores, cfg, song, audio, title):
        self.rec, self.cfg, self.song, self.audio, self.title = rec, cfg, Path(song), Path(audio), title
        n = len(rec.tcap)
        if n < 30 or len(rec.marks[0]) < 2:
            self.clips, self.ok = [], False
            return
        perf, songt = np.array(rec.marks[0]), np.array(rec.marks[1])
        # temps chanson de chaque image enregistrée (pause : temps figé, images ignorées à la lecture)
        st = np.interp(np.array(rec.tcap[:n]), perf, songt) - cfg.cam_latency
        self.st = np.maximum.accumulate(st)
        self.t0, self.t1 = float(max(0.0, self.st[0])), float(self.st[-1])
        self.clips = pick_windows(scores, cfg, cfg.highlight_seconds, self.t0, self.t1)
        self.ok = bool(self.clips)
        self.size = rec.size
        # jugements par joueur : (instant d'affichage = fin du move, libellé)
        p = cfg.move_period
        self.judg = [[((h["move"] + 1) * p, h["label"]) for h in sc.history if h["label"] != "SKIP"]
                     for sc in scores]
        self.judg_t = [np.array([t for t, _ in j]) for j in self.judg]
        self.head_t = np.array([t for t, _ in rec.heads]) if rec.heads else np.zeros(0)
        # écran de jeu (haut de l'export) ; absent ou trop court : export caméra seule
        m = len(rec.scr_t)
        self.scr_st = np.maximum.accumulate(np.array(rec.scr_t[:m])) if m >= 30 else None
        self.out_size = (self.size[0], self.size[1] + (rec.scr_size[1] if self.scr_st is not None else 0))
        self.saved = {}         # clé -> "saving" | "saved" | "error"
        for c in self.clips:
            c["poster"] = self._frame_at(c["a"] + 0.5)

    # ---------------------------------------------------------------- images
    def index(self, s):
        """Image enregistrée correspondant au temps chanson s (la dernière capturée avant s)."""
        return int(np.clip(np.searchsorted(self.st, s, side="right") - 1, 0, len(self.st) - 1))

    def _frame_at(self, s):
        cap = cv2.VideoCapture(str(self.rec.path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.index(s))
        ok, f = cap.read()
        cap.release()
        return f if ok else None

    def scr_index(self, s):
        return int(np.clip(np.searchsorted(self.scr_st, s, side="right") - 1, 0, len(self.scr_st) - 1))

    def reader(self, a):
        r = _SeqReader(self.rec.path, self.index(a))
        self.rec.readers.append(r)
        return r

    # ---------------------------------------------------------------- incrustations
    def _skeletons(self, surf, s, rect):
        """Squelettes de la pose la plus proche de l'image caméra affichée (et non de s : la caméra est
        légèrement en retard, le squelette glisserait devant le joueur)."""
        t = self.st[self.index(s)]
        i = int(np.searchsorted(self.head_t, t))
        i = min((j for j in (i - 1, i) if 0 <= j < len(self.head_t)), key=lambda j: abs(self.head_t[j] - t))
        if abs(self.head_t[i] - t) > 0.15:          # pas de pose à cet instant : rien plutôt que faux
            return
        k, thr = rect.w / self.size[0], self.cfg.kpt_conf
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)      # fin et transparent, comme sur les coachs
        for p, kp in enumerate(self.rec.poses[i]):
            if kp is None:
                continue
            for a, b in EDGES:
                if kp[a, 2] >= thr and kp[b, 2] >= thr:
                    pygame.draw.line(layer, (*hud.pcolor(p), SKEL_ALPHA), [float(v) * k for v in kp[a, :2]],
                                     [float(v) * k for v in kp[b, :2]], max(2, rect.w // 320))
        surf.blit(layer, rect)

    def overlays(self, surf, s, rect):
        """Squelette de chaque joueur, puis ses jugements récents, petits, au-dessus de sa tête, sans se
        chevaucher."""
        if not len(self.head_t):
            return
        self._skeletons(surf, s, rect)
        i = int(np.clip(np.searchsorted(self.head_t, s), 0, len(self.head_t) - 1))
        if abs(self.head_t[i] - s) > 0.4:
            return
        heads = self.rec.heads[i][1]
        k = rect.w / self.size[0]
        placed = []
        for p, (jt, jl) in enumerate(zip(self.judg_t, self.judg)):
            j = int(np.searchsorted(jt, s, side="right")) - 1
            if j < 0 or p >= len(heads) or heads[p] is None:
                continue
            age = s - jt[j]
            if age > SHOW + FADE:
                continue
            alpha = 255 if age < SHOW else int(255 * (1 - (age - SHOW) / FADE))
            img = _judge_tag(p, jl[j][1])
            x, y = rect.x + heads[p][0] * k, rect.y + heads[p][1] * k
            r = img.get_rect(midbottom=(int(x), int(y - hud.px(4))))
            if r.top < rect.top:                   # tête en haut de l'image : à côté, pas sur le visage
                r = img.get_rect(midleft=(int(x + hud.px(30)), int(y + r.h)))
            for _ in range(len(placed) + 1):       # chevauchement : on remonte d'un cran
                hit = next((q for q in placed if r.colliderect(q)), None)
                if hit is None:
                    break
                r.bottom = hit.top - 1
            r.clamp_ip(rect)
            placed.append(r)
            if alpha < 255:
                img = img.copy()
                img.set_alpha(alpha)
            surf.blit(img, r)

    # ---------------------------------------------------------------- export
    def save(self, key, a, b):
        """Encode [a, b] (temps chanson) en MP4 H.264 + musique, en arrière-plan."""
        out_dir = self.song.parent.parent / "clips"
        out_dir.mkdir(parents=True, exist_ok=True)
        name = {"best": "meilleur", "worst": "pire", "full": "partie"}[key]
        out = out_dir / f"{self.song.name}_{time.strftime('%Y-%m-%d_%Hh%M-%S')}_{name}.mp4"
        self.saved[key] = "saving"
        th = threading.Thread(target=self._encode, args=(key, a, b, out), daemon=True)
        self.rec.savers.append(th)
        th.start()

    def _labelled(self, f, s):
        """Copie de l'image caméra avec les jugements incrustés (comme à l'écran)."""
        h, w = f.shape[:2]
        buf = bytearray(f.tobytes())
        surf = pygame.image.frombuffer(buf, (w, h), "BGR")
        self.overlays(surf, s, surf.get_rect())
        return np.frombuffer(buf, np.uint8).reshape(h, w, 3)

    def _encode(self, key, a, b, out):
        part = out.with_suffix(".part.mp4")
        w, h = self.out_size
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
               "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(self.audio),
               "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
               str(part)]
        proc = rd = rs = None
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            rd = _SeqReader(self.rec.path, self.index(a))
            if self.scr_st is not None:
                rs = _SeqReader(self.rec.scr_path, self.scr_index(a))
                blank = np.zeros((self.rec.scr_size[1], w, 3), np.uint8)
            for s in np.arange(a, b, 1 / 30):
                f = rd.get(self.index(s))
                if f is None:
                    continue
                f = self._labelled(f, s)
                if rs is not None:          # écran de jeu en haut, caméra en bas
                    g = rs.get(self.scr_index(s))
                    f = np.vstack((blank if g is None else g, f))
                proc.stdin.write(f.tobytes())
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg a échoué ({proc.returncode})")
            os.replace(part, out)
            self.saved[key] = "saved"
            print(f"[highlights] vidéo enregistrée : {out}")
        except Exception as e:
            self.saved[key] = "error"
            print(f"[highlights] enregistrement impossible : {e}")
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
        finally:
            for r in (rd, rs):
                if r is not None:
                    r.close()


_jtags = {}


def _judge_tag(p, label):
    """« P1 » couleur du joueur + « GOOD » couleur du jugement, en une seule étiquette (cache)."""
    key = (p, label, hud.U)
    if key not in _jtags:
        a = hud.tag_surface(f"P{p + 1}", 15, hud.pcolor(p))
        b = hud.tag_surface(label, 15, hud.JUDGE_COL.get(label, (255, 255, 255)))
        ov = hud.px(5)                      # chevauchement des marges : un espace entre les deux
        out = pygame.Surface((a.get_width() + b.get_width() - ov, max(a.get_height(), b.get_height())),
                             pygame.SRCALPHA)
        out.blit(a, (0, 0))
        out.blit(b, (a.get_width() - ov, 0))
        _jtags[key] = out
    return _jtags[key]


class _SeqReader:
    """Lecture séquentielle de la vidéo temporaire (saut en avant par grab, jamais en arrière)."""

    def __init__(self, path, start):
        self.cap = cv2.VideoCapture(str(path))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        self.pos, self.frame = start - 1, None

    def get(self, idx):
        while self.pos < idx:
            if self.pos < idx - 1:
                ok = self.cap.grab()
                self.pos += 1
                if not ok:
                    break
                continue
            ok, f = self.cap.read()
            self.pos += 1
            if ok:
                self.frame = f
            break
        return self.frame

    def close(self):
        self.cap.release()


# -------------------------------------------------------------------- écran
def layout(W, H, aspect):
    """Deux fenêtres côte à côte + boutons. -> (panes, save_btns, full_btn)."""
    px = hud.px
    gap = px(30)
    pw = (W - 3 * gap) // 2
    ph = int(pw / aspect)
    max_h = H - px(120) - px(250)
    if ph > max_h:
        ph = max_h
        pw = int(ph * aspect)
    x0 = (W - 2 * pw - gap) // 2
    top = px(120)
    panes = [pygame.Rect(x0 + i * (pw + gap), top, pw, ph) for i in range(2)]
    save = [pygame.Rect(r.centerx - px(130), r.bottom + px(52), px(260), px(46)) for r in panes]
    full = pygame.Rect(W // 2 - px(210), save[0].bottom + px(28), px(420), px(50))
    return panes, save, full


SAVE_TXT = {None: "Enregistrer", "saving": "Enregistrement…", "saved": "Enregistré !", "error": "Échec"}
