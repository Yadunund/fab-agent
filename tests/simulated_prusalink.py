"""A PrusaLink server for tests: digest sign-in, states, files and jobs as Prusa's API describes them."""

import contextlib
import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote


class _Fake(BaseHTTPRequestHandler):
    REALM, NONCE = "Printer API", "5f1c0ffee"

    def log_message(self, *a):
        pass

    def reply(self, code, body=None, headers=()):
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(code)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorised(self):
        got = dict((k, a or b) for k, a, b in re.findall(r'(\w+)=(?:"([^"]*)"|([^\s,]+))', self.headers.get("Authorization", "")))
        md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
        ha1, ha2 = md5(f"maker:{self.REALM}:{self.server.password}"), md5(f"{self.command}:{self.path}")
        want = md5(":".join([ha1, self.NONCE, got.get("nc", ""), got.get("cnonce", ""), "auth", ha2]))
        return got.get("username") == "maker" and got.get("nonce") == self.NONCE and got.get("uri") == self.path and got.get("response") == want

    def handle_any(self):
        s = self.server
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if not self.authorised():
            return self.reply(401, None, [("WWW-Authenticate", f'Digest realm="{self.REALM}", nonce="{self.NONCE}", qop="auth", algorithm=MD5')])
        route = (self.command, self.path)
        active = s.state in ("PRINTING", "PAUSED", "BUSY")
        if route == ("GET", "/api/v1/status"):
            job = {"job": {"id": s.job_id, "progress": 1.0, "time_remaining": 600}} if s.file and active else {}
            return self.reply(200, {"printer": {"state": s.state, "temp_nozzle": 25.0}, **job})
        if route == ("GET", "/api/v1/job"):
            if not (s.file and active):
                return self.reply(204)
            return self.reply(200, {"id": s.job_id, "state": s.state, "file": {"name": "SHORT~1.GCO", "display_name": s.file}})
        if self.path.startswith("/api/v1/files/usb/"):
            name = unquote(self.path.removeprefix("/api/v1/files/usb/"))
            if self.command == "PUT":
                if not s.usb:
                    return self.reply(404)
                if name in s.files and self.headers.get("Overwrite") != "?1":
                    return self.reply(409)
                if active and name == s.file:
                    return self.reply(409)
                s.files[name] = body
                if self.headers.get("Print-After-Upload") == "?1" and not active:
                    s.file, s.state, s.job_id = name, "PRINTING", s.job_id + 1
                return self.reply(201)
            if self.command == "POST":
                if name not in s.files:
                    return self.reply(404)
                if s.state not in ("IDLE", "READY", "FINISHED", "STOPPED"):
                    return self.reply(409)
                s.file, s.state, s.job_id = name, "PRINTING", s.job_id + 1
                return self.reply(204)
        if self.command == "DELETE" and self.path == f"/api/v1/job/{s.job_id}" and active:
            s.state = "STOPPED"
            return self.reply(204)
        return self.reply(404)

    do_GET = do_PUT = do_POST = do_DELETE = handle_any


@contextlib.contextmanager
def simulated_prusalink(password="secret"):
    s = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    s.password, s.state, s.file, s.files, s.job_id, s.usb = password, "IDLE", None, {}, 40, True
    s.url = f"http://127.0.0.1:{s.server_port}"
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        yield s
    finally:
        s.shutdown()
        s.server_close()
