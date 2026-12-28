"""Resolve local runtime paths independently of the installed package."""

import os
from pathlib import Path


def state_directory():
    root = Path(os.environ.get("DHAKA_RAG_STATE_DIR") or (Path.cwd() / ".dhaka-rag")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root
