"""Local deployment paths. This module never reads an operator profile."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("RODEX_ROOT", Path.home() / ".local" / "share" / "rodex")).expanduser().resolve()
