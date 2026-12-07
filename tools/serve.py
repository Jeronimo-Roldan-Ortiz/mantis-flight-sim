#!/usr/bin/env python3
"""Static server for the sim + POST /upload/<name> to save rendered videos into ./renders/."""
import os, re, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'renders')


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def do_POST(self):
        m = re.fullmatch(r'/upload/([A-Za-z0-9_.-]{1,80}\.(mp4|webm|png|json|wav))', self.path)
        if not m:
            self.send_error(400, 'bad name')
            return
        n = int(self.headers.get('Content-Length', 0))
        if n <= 0 or n > 2_000_000_000:
            self.send_error(400, 'bad length')
            return
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, m.group(1))
        with open(path, 'wb') as fh:
            left = n
            while left:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                fh.write(chunk)
                left -= len(chunk)
        self.send_response(200)
        self.send_header('Content-Type', 'text/plain')
        self.end_headers()
        self.wfile.write(f'saved {path} ({n} bytes)'.encode())


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
