#!/usr/bin/env python3
"""Convenience launcher so the PoC can be run as `python run.py`.

Equivalent to `python -m src.main` but works from the project root without the
module flag. All CLI arguments are forwarded.
"""

from src.main import main

if __name__ == "__main__":
    main()
