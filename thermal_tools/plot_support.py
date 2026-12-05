"""Environment helpers for thermal figure rendering."""
import shutil


def configure_font(font_manager, font_dir):
    if font_dir:
        for filename in ("calibri.ttf", "calibrib.ttf"):
            path = font_dir / filename
            if not path.is_file():
                raise FileNotFoundError(path)
            font_manager.fontManager.addfont(str(path))
    available = font_manager.get_font_names()
    return next(name for name in ("Calibri", "Carlito", "Liberation Sans", "DejaVu Sans") if name in available)


def ghostscript():
    for name in ("gs", "gswin64c", "gswin32c"):
        path = shutil.which(name)
        if path:
            return path
    raise RuntimeError("Install Ghostscript and make it available on PATH.")
