"""Windows-side port forwarder: forwards local port 9090 to WSL."""
import http.server
import urllib.request
import threading
import sys

WSL_PORT = 9090

class ProxyHandler(http.server.BaseHTTPRequestHandler):
    def do_ALL(self):
        url = f"http://127.0.0.1:{WSL_PORT}{self.path}"
        try:
            req = urllib.request.Request(url, method=self.command)
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length) if content_length > 0 else None
            if body:
                req.data = body
            for key, val in self.headers.items():
                if key.lower() not in ('host', 'content-length', 'transfer-encoding'):
                    req.add_header(key, val)
            with urllib.request.urlopen(req, timeout=300) as resp:
                self.send_response(resp.status)
                for key, val in resp.getheaders():
                    if key.lower() not in ('transfer-encoding',):
                        self.send_header(key, val)
                self.end_headers()
                self.wfile.write(resp.read())
        except Exception as e:
            self.send_error(502, str(e))

    do_GET = do_ALL
    do_POST = do_ALL
    do_PUT = do_ALL
    do_DELETE = do_ALL

    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    listen_port = int(sys.argv[1]) if len(sys.argv) > 1 else 9090
    server = http.server.HTTPServer(("0.0.0.0", listen_port), ProxyHandler)
    print(f"Forwarding 0.0.0.0:{listen_port} -> 127.0.0.1:{WSL_PORT}")
    server.serve_forever()
