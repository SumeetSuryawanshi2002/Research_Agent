"""
Start the control panel:  python -m ui [--host 127.0.0.1] [--port 8765]

Binds to localhost by default. On the server, either SSH-tunnel the port
(ssh -L 8765:127.0.0.1:8765 user@server) or pass --host 0.0.0.0 behind a firewall:
the panel has no authentication of its own.
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m ui")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--reload", action="store_true", help="auto-reload on code changes (development)")
    args = parser.parse_args()

    import uvicorn

    print(f"Research-agent control panel: http://{args.host}:{args.port}")
    uvicorn.run("ui.server:app", host=args.host, port=args.port, reload=args.reload, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
