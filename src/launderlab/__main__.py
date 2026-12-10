"""Module entrypoint for `python -m launderlab`."""

from __future__ import annotations

import sys

from launderlab.cli import main

if __name__ == "__main__":
    sys.exit(main())
