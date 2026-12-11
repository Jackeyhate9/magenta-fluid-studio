#!/usr/bin/env python3
"""Native Windows Desktop Shell for Magenta Fluid Studio (pywebview + WebView2).

- Launches WSL2 `studio_server.py` in the background (no console flash).
- Renders the Fluid Studio interface inside a native frameless Windows desktop window
  (never opens Chrome/Edge browser).
- Wires native window drag, close, minimize, maximize, and Always-On-Top controls.
- Automatically stops the WSL2 backend and frees port 7868 when the window closes.
"""

from __future__ import annotations

import atexit
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import webview

BASE_DIR = Path(__file__).resolve().parent
PORT = int(os.environ.get("MRT3_PORT", "7868"))
URL = f"http://127.0.0.1:{PORT}/"


def _win_to_wsl_path(p: Path) -> str:
    """Convert a Windows path like D:\\foo\\bar to /mnt/d/foo/bar for WSL2."""
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return s.replace("\\", "/")


WSL_START_SCRIPT = _win_to_wsl_path(BASE_DIR / "start_fluid_studio.sh")
WSL_SERVER_SCRIPT = _win_to_wsl_path(BASE_DIR / "studio_server.py")

_BACKEND_PROC: subprocess.Popen | None = None
_WINDOW: webview.Window | None = None
_IS_MAXIMIZED = False
_IS_ON_TOP = False


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.35):
            return True
    except OSError:
        return False


def _start_backend() -> None:
    global _BACKEND_PROC
    if _port_open(PORT):
        return
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    _BACKEND_PROC = subprocess.Popen(
        ["wsl.exe", "-d", "Ubuntu", "--", "bash", WSL_START_SCRIPT],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    # Wait up to 15s for FastAPI server to answer /api/status
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(50):
        try:
            with opener.open(f"http://127.0.0.1:{PORT}/api/status", timeout=0.8) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"WSL2 后端未能在 15 秒内启动 (127.0.0.1:{PORT})")


def _stop_backend() -> None:
    global _BACKEND_PROC
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        subprocess.run(
            ["wsl.exe", "-d", "Ubuntu", "--", "pkill", "-f", WSL_SERVER_SCRIPT],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            creationflags=creationflags,
        )
    except Exception:
        pass
    if _BACKEND_PROC is not None and _BACKEND_PROC.poll() is None:
        try:
            _BACKEND_PROC.terminate()
            _BACKEND_PROC.wait(timeout=3)
        except Exception:
            try:
                _BACKEND_PROC.kill()
            except Exception:
                pass
    _BACKEND_PROC = None


class DesktopBridge:
    """Exposed to frontend JS as `window.pywebview.api`."""

    def close_app(self) -> None:
        if _WINDOW is not None:
            _WINDOW.destroy()

    def minimize_app(self) -> None:
        if _WINDOW is not None:
            _WINDOW.minimize()

    def toggle_maximize(self) -> bool:
        global _IS_MAXIMIZED
        if _WINDOW is None:
            return False
        if _IS_MAXIMIZED:
            _WINDOW.restore()
            _IS_MAXIMIZED = False
        else:
            _WINDOW.maximize()
            _IS_MAXIMIZED = True
        return _IS_MAXIMIZED

    def toggle_on_top(self) -> bool:
        global _IS_ON_TOP
        if _WINDOW is None:
            return False
        _IS_ON_TOP = not _IS_ON_TOP
        _WINDOW.on_top = _IS_ON_TOP
        return _IS_ON_TOP


def main() -> int:
    global _WINDOW
    atexit.register(_stop_backend)
    _start_backend()

    bridge = DesktopBridge()
    _WINDOW = webview.create_window(
        title="流光视界 · Magenta Fluid Studio",
        url=URL,
        js_api=bridge,
        width=1200,
        height=740,
        min_size=(860, 560),
        frameless=True,
        easy_drag=False,
        resizable=True,
        background_color="#090c15",
    )
    _WINDOW.events.closed += _stop_backend
    webview.start(debug=False)
    _stop_backend()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
