#!/usr/bin/env python
"""Start the Phase 1 dashboard and open it in the browser.

    python start_dashboard.py              # http://127.0.0.1:8765
    python start_dashboard.py --port 9000 --no-browser

The server listens on 127.0.0.1 only (this computer), so the corpus videos are never exposed
to the network. Stop it with Ctrl+C in this window.
"""
import argparse
import sys
import threading
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    try:
        import uvicorn
    except ImportError:
        sys.exit("The dashboard needs its extra packages:  pip install -r requirements-dashboard.txt")
    url = f"http://127.0.0.1:{a.port}"
    print(f"\n  Phase 1 dashboard running at {url}\n  (Ctrl+C to stop)\n")
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run("dashboard.server:app", host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
