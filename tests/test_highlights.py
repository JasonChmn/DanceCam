"""Choix du meilleur / pire passage (fenêtre glissante sur les notes des moves)."""
import os
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from webcamdance.config import Config  # noqa: E402
from webcamdance.highlights import Highlights, Recorder, pick_windows  # noqa: E402


def _player(scores):
    """scores : liste de notes par move (None = move non jugé)."""
    return SimpleNamespace(history=[{"move": m, "score": s, "label": "SKIP" if s is None else "OK"}
                                    for m, s in enumerate(scores)])


def test_meilleur_et_pire_sans_chevauchement():
    cfg = Config()
    notes = [0.6] * 40
    notes[10:17] = [0.95] * 7          # passage brillant
    notes[25:32] = [0.2] * 7           # passage raté
    best, worst = pick_windows([_player(notes)], cfg, 5, 0.0, 100.0)
    p = cfg.move_period
    assert best["a"] == 10 * p and best["label"] == "PERFECT"
    assert worst["a"] == 25 * p and worst["label"] == "MISS"
    assert worst["a"] >= best["b"] or worst["b"] <= best["a"]


def test_moves_sans_la_moitie_des_joueurs_ignores():
    cfg = Config()
    p = cfg.move_period
    seul = [0.6] * 40
    seul[20:30] = [0.1] * 10           # seul joueur encore détecté, et il rate
    absents = [0.6] * 20 + [None] * 10 + [0.6] * 10
    wins = pick_windows([_player(seul)] + [_player(absents) for _ in range(3)], cfg, 5, 0.0, 100.0)
    for w in wins:                     # 1 joueur jugé sur 4 : ces moves ne comptent pas
        assert w["b"] <= 20 * p or w["a"] >= 30 * p or w["mean"] > 0.3


def test_partie_trop_courte():
    assert pick_windows([_player([0.5] * 4)], Config(), 5, 0.0, 100.0) == []


def test_fenetre_dans_l_enregistrement():
    cfg = Config()
    wins = pick_windows([_player([0.5] * 40)], cfg, 5, 2.0, 20.0)
    assert all(w["a"] >= 2.0 and w["b"] <= 20.0 for w in wins)


def test_debut_de_danse_ecarte():
    cfg = Config()
    p = cfg.move_period
    notes = [None] * 8 + [0.1] * 6 + [0.6] * 40   # intro, puis mise en place ratée
    notes[30:37] = [0.3] * 7
    wins = pick_windows([_player(notes)], cfg, 5, 0.0, 100.0)
    assert all(w["a"] >= 8 * p + cfg.highlight_skip_start - 1e-9 for w in wins)
    assert wins[1]["a"] == 30 * p


def test_squelette_joueur_incruste():
    pygame.init()
    kp = np.ones((17, 3), np.float32)
    kp[:, 0], kp[:, 1] = np.linspace(400, 800, 17), np.linspace(100, 600, 17)
    rec = SimpleNamespace(scale=0.75, heads=[], poses=[])
    Recorder.add_heads(rec, 1.0, [kp, None], 0.35)
    hl = Highlights.__new__(Highlights)
    hl.rec, hl.cfg, hl.size = rec, Config(), (960, 540)
    hl.st, hl.head_t = np.arange(0, 5, 1 / 30), np.array([1.0])
    hl.judg, hl.judg_t = [[], []], [np.zeros(0), np.zeros(0)]
    surf = pygame.Surface((960, 540))
    hl.overlays(surf, 3.0, surf.get_rect())            # aucune pose à cet instant
    assert not pygame.surfarray.array3d(surf).any()
    hl.overlays(surf, 1.02, surf.get_rect())
    r, g, b = surf.get_at((int((kp[5, 0] + kp[6, 0]) / 2 * 0.75), int((kp[5, 1] + kp[6, 1]) / 2 * 0.75)))[:3]
    assert 60 < b < 200 and r == 0                     # épaules : trait cyan transparent
    pygame.quit()
