"""Chaque texte affiché a sa traduction anglaise, avec les mêmes trous."""
import ast
import string
from pathlib import Path

from webcamdance import highlights, i18n, menu, play

SRC = Path(i18n.__file__).parent


def _keys():
    out = {v for _, label, _, help_ in menu.OPTIONS for v in (label, help_)}
    out |= {lab for _, lab in play.PAUSE_ITEMS} | set(highlights.SAVE_TXT.values())
    out |= {"haut", "moyen", "bas", "Le plus synchro", "Roi du combo", "Machine à PERFECT",
            "Refaire (R)", "Même coach (T)", "Commencer (Entrée)"}
    for f in SRC.glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "tr" and isinstance(n.args[0], ast.Constant):
                out.add(n.args[0].value)
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "hints":
                out |= {e.value for e in n.value.elts}
    return out


def _holes(s):
    return {f for _, f, _, _ in string.Formatter().parse(s) if f}


def test_all_translated():
    keys = _keys()
    assert not keys - set(i18n.EN), "textes sans traduction"
    assert not set(i18n.EN) - keys, "traductions inutilisées"
    assert all(_holes(k) == _holes(v) for k, v in i18n.EN.items())


def test_tr():
    try:
        i18n.set_lang("en")
        assert i18n.tr("{n} bras levé(s)", n=3) == "3 with arms raised"
        i18n.set_lang(None)             # settings.json sans langue : français
        assert i18n.tr("Réglages") == "Réglages"
    finally:
        i18n.set_lang("fr")
