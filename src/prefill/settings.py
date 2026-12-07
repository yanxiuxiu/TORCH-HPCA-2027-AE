import os
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
_settings = None


def configure(path):
    global _settings
    with Path(path).open(encoding="utf-8") as source:
        _settings = yaml.safe_load(source)


def config():
    if _settings is None:
        configure(ROOT / "configs" / "prefill.yaml")
    return _settings


def select_font(font_dir=None):
    from matplotlib import font_manager

    supplied = font_dir or os.environ.get("PREFILL_FONT_DIR")
    if supplied:
        candidates = sorted(Path(supplied).glob("*.ttf"))
        if not candidates:
            raise ValueError("PREFILL_FONT_DIR does not contain any TrueType fonts")
        for path in candidates:
            font_manager.fontManager.addfont(str(path))
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((f for f in config()["plot"]["preferred_fonts"] if f in installed), "DejaVu Sans")
