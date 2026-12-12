#!/usr/bin/env python3
"""Thin entry point: serve the fermi3d webapp (gallery + upload + job API).

The real implementation lives in fermi3d.webapp.server so the whole stack is
importable and testable as a package; this file only exists so
`showcase/serve.py --port 8899` keeps working for serve.sh and the systemd unit.

Usage:
    showcase/serve.py [--host 0.0.0.0] [--port 8899]
"""

from __future__ import annotations

from fermi3d.webapp.server import main

if __name__ == "__main__":
    raise SystemExit(main())
