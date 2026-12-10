"""Local Gradio launch script for LaunderLab (127.0.0.1)."""

from __future__ import annotations

import argparse

from launderlab.config import load_app_settings
from launderlab.ui.gradio_app import launch_app


def main() -> None:
    settings = load_app_settings()
    parser = argparse.ArgumentParser(description="Launch the local LaunderLab Gradio interface.")
    parser.add_argument("--host", default=settings.default_host, help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=settings.default_port, help="Bind port (default 7860).")
    args = parser.parse_args()
    launch_app(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
