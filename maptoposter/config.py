"""
Program-wide paths and settings from the environment.

Read once, at import time. Modules that use a value read it as an attribute
of this module (config.CACHE_DIR), so a test that patches it here reaches
every reader.

Environment:
  CACHE_DIR    Cache directory (default: ./cache).
"""

import os
from pathlib import Path

CACHE_DIR_PATH = os.environ.get("CACHE_DIR", "cache")
CACHE_DIR = Path(CACHE_DIR_PATH)

# Text encoding of the program's own files (themes, layers.json, SVG output).
FILE_ENCODING = "utf-8"
