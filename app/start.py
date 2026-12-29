"""Opens the tender classifier in your browser. It needs Python 3.9 or newer and nothing else.

python start.py
"""
import json, sys, threading, unicodedata, urllib.request, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if sys.version_info < (3, 9):
    sys.exit('This needs Python 3.9 or newer: https://www.python.org/downloads')

from model import Model  # noqa: E402

HERE = Path(__file__).resolve().parent
PORT = 8011
URL = f'http://127.0.0.1:{PORT}'
MAX_TITLES, MAX_CHARS = 500, 500
FILES = {'/': ('page.html', 'text/html; charset=utf-8'), '/example': ('example.json', 'application/json'),
         **{f'/font/{w}': (f'fonts/montserrat-latin-{w}-normal.woff2', 'font/woff2') for w in (500, 600, 800)}}
model = None


def sort(titles):
    """The model's three best categories for each title. Errors are short codes; the page says them in its language."""
    if not isinstance(titles, list) or not all(isinstance(t, str) for t in titles):
        raise ValueError('unreadable')
    titles = [unicodedata.normalize('NFC', ' '.join(t.split())) for t in titles]
    titles = [t for t in titles if t]
    if not titles:
        raise ValueError('empty')
    if len(titles) > MAX_TITLES:
        raise ValueError('many')
    if max(map(len, titles)) > MAX_CHARS:
        raise ValueError('long')
    return [{'title': t, 'top': model.top(t)} for t in titles]


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind='application/json', status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode('utf8')
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Only this computer's own page may use the app, not another site open in the browser."""
        if self.headers.get('Host', '').rsplit(':', 1)[0] in ('127.0.0.1', 'localhost'):
            return True
        self.reply({'error': 'Open the app at ' + URL}, status=400)

    def do_GET(self):
        if not self.local():
            return
        if self.path not in FILES:
            return self.reply({'error': 'not found'}, status=404)
        name, kind = FILES[self.path]
        self.reply((HERE / name).read_bytes(), kind)

    def do_POST(self):
        size = int(self.headers.get('Content-Length') or 0)
        body = self.rfile.read(min(size, 2_000_000))
        if not self.local():
            return
        if self.path != '/sort' or self.headers.get('Content-Type') != 'application/json':
            return self.reply({'error': 'not found'}, status=404)
        try:
            self.reply(sort(json.loads(body).get('titles')))
        except (ValueError, AttributeError) as e:
            self.reply({'error': 'unreadable' if isinstance(e, (json.JSONDecodeError, AttributeError)) else str(e)}, status=400)

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != 'win32'  # on Windows this would let two copies share the port


def main():
    global model
    try:
        server = Server(('127.0.0.1', PORT), Handler)
    except OSError:
        try:
            ours = b'Tender classifier' in urllib.request.urlopen(URL, timeout=3).read()
        except OSError:
            ours = False
        if not ours:
            sys.exit(f'Another program is using port {PORT}. Close it, then run this again.')
        print(f'Already running: {URL}')
        webbrowser.open(URL)
        return
    model = Model()
    print(f'Ready: {URL}  (press Ctrl+C here to stop)', flush=True)
    threading.Timer(0.5, webbrowser.open, [URL]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
