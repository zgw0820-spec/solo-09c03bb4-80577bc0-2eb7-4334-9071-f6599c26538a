"""Module-level ASGI app built from environment configuration."""

import os

from .main import create_app

app = create_app(os.environ.get("STATE_DIR", "/data/head_state"))
