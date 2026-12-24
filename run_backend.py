"""Reliable cross-shell launcher for the FastAPI backend.

Fixes common Windows / OneDrive / Uvicorn reloader issues:
- Scopes WatchFiles exclusively to `backend/` and `ml/` (~28 files) instead of
  the entire repository root (20,000+ files across `.venv/` and `frontend/node_modules/`).
- Guarantees the repository root is on `sys.path` regardless of current working directory.
- Detects port conflicts upfront with a clear diagnostic message instead of a raw WinError.
- Supports `--no-reload` to skip the dual-process reloader when you want fastest startup.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the NetGuard AI FastAPI backend.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help="Disable auto-reload (faster startup on Windows/OneDrive, single process).",
    )
    args = parser.parse_args()

    if _is_port_in_use(args.host, args.port):
        print(
            f"[error] Port {args.port} on {args.host} is already in use.\n"
            f"        Stop the existing process or run with `--port 8001`.",
            file=sys.stderr,
        )
        sys.exit(1)

    import uvicorn

    reload_enabled = not args.no_reload
    reload_dirs = [str(REPO_ROOT / "backend"), str(REPO_ROOT / "ml")] if reload_enabled else None

    print(
        f"[backend] Starting FastAPI on http://{args.host}:{args.port} "
        f"(reload={'on: backend/, ml/' if reload_enabled else 'off'})"
    )
    uvicorn.run(
        "backend.app.main:app",
        host=args.host,
        port=args.port,
        reload=reload_enabled,
        reload_dirs=reload_dirs,
        app_dir=str(REPO_ROOT),
    )


if __name__ == "__main__":
    main()
