#!/usr/bin/env python3
"""NeonAntigrav · The Grand Circumpunct Observatory local web server."""
import argparse
import functools
import http.server
import json
import os
import socketserver
import webbrowser
from pathlib import Path


class ObservatoryHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".py": "text/plain; charset=utf-8",
        ".cpp": "text/plain; charset=utf-8",
        ".tex": "text/plain; charset=utf-8",
        ".bib": "text/plain; charset=utf-8",
        ".md": "text/plain; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    def send_head(self):
        # Never serve hidden files or folders (.git, .claude, ...).
        rel = os.path.relpath(self.translate_path(self.path), self.directory)
        if any(part.startswith(".") and part not in (".", "..") for part in rel.split(os.sep)):
            self.send_error(404, "File not found")
            return None
        return super().send_head()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class ReusableTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


def _inventory_summary(root: Path) -> str:
    labs_n, proofs_n = 0, 0
    manifest = root / "data" / "labs.json"
    if manifest.exists():
        try:
            st = json.loads(manifest.read_text()).get("stats", {})
            labs_n = int(st.get("labCount", 0))
            proofs_n = int(st.get("proofCount", 0))
        except Exception:
            pass
    explorers_n = len(list((root / "research").glob("*_explorer.html"))) if (root / "research").exists() else 0
    papers_n = len([p for p in (root / "paper").iterdir() if p.is_dir() and (p / "main.tex").exists()]) if (root / "paper").exists() else 0
    return f"Serving {labs_n} interactive labs, {proofs_n} Python proofs, {explorers_n} research studies & {papers_n} preprints"


def main():
    parser = argparse.ArgumentParser(description="Serve NeonAntigrav Observatory locally.")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--open", action="store_true", help="Open the Observatory in your default browser")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    handler = functools.partial(ObservatoryHandler, directory=str(root))

    with ReusableTCPServer((args.host, args.port), handler) as httpd:
        url = f"http://{args.host}:{args.port}/"
        print(f"⊙ NeonAntigrav Observatory running at {url}")
        print(f"  {_inventory_summary(root)} from {root}")
        print("  Press Ctrl+C to stop.")
        if args.open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n⊙ Observatory server stopped.")


if __name__ == "__main__":
    main()
