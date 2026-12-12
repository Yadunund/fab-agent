"""An OctoPrint server for tests, as its REST documentation describes it: API key, printer states, files and jobs.

Run it to try the commands by hand:  python simulated_octoprint.py PORT KEY [SECONDS_PER_PRINT]
"""

import contextlib
import email.parser
import email.policy
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

# word OctoPrint shows -> flags that are true
FLAGS = {"Operational": {"operational", "ready"}, "Starting": {"operational", "printing"}, "Printing": {"operational", "printing"},
         "Pausing": {"operational", "printing", "pausing"}, "Paused": {"operational", "paused"},
         "Resuming": {"operational", "printing", "resuming"}, "Cancelling": {"operational", "printing", "cancelling"},
         "Finishing": {"operational", "printing", "finishing"}, "Transferring file to SD": {"operational"},
         "Error": {"error", "closedOrError"}, "Offline": {"closedOrError"}, "Offline after error": {"error", "closedOrError"},
         "Connecting": set(), "Something new": {"operational", "ready"}}
ACTIVE = {"Starting", "Printing", "Pausing", "Paused", "Resuming", "Cancelling", "Finishing"}


class _Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body=None):
        data = body if isinstance(body, bytes) else b"" if body is None else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def form(self, body):
        head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
        m = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(head + body)
        return {p.get_param("name", header="content-disposition"): (p.get_filename(), p.get_payload(decode=True)) for p in m.iter_parts()}

    def handle_any(self):
        s = self.server
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        path = unquote(urlsplit(self.path).path)
        if self.headers.get("X-Api-Key") != s.key:
            return self.reply(403, {"error": "You don't have the permission to access the requested resource."})
        if s.word == "Printing" and s.seconds and time.time() - s.began > s.seconds:
            s.word, s.done = "Operational", 100.0
        flags = FLAGS[s.word]
        s.calls.append((self.command, path))
        if self.command == "GET" and path == "/api/job":
            if s.word == "Printing" and s.seconds:
                s.done = round(100 * (time.time() - s.began) / s.seconds, 2)
            left = 600 if s.word in ACTIVE else None
            return self.reply(200, {"job": {"file": {"name": s.file, "origin": "local" if s.file else None}},
                                    "progress": {"completion": s.done, "printTimeLeft": left}, "state": s.word})
        if self.command == "GET" and path == "/api/printer":
            if "operational" not in flags:
                return self.reply(409, {"error": "Printer is not operational"})
            names = ("operational", "paused", "printing", "pausing", "cancelling", "sdReady", "error", "ready", "closedOrError", "resuming", "finishing")
            return self.reply(200, {"state": {"text": s.word, "flags": {n: n in flags for n in names}}})
        if self.command == "GET" and path.startswith("/downloads/files/local/"):
            name = path.removeprefix("/downloads/files/local/")
            return self.reply(200, s.files[name]) if name in s.files else self.reply(404)
        if self.command == "POST" and path == "/api/files/local":
            form = self.form(body)
            if "file" not in form:
                return self.reply(400)
            name, data = form["file"]
            if not name.endswith((".gcode", ".gco", ".g")):
                return self.reply(415)
            if s.word in ACTIVE and name == s.file:
                return self.reply(409)
            s.files[name] = data
            if form.get("print", (None, b""))[1] == b"true" and s.word == "Operational":
                self.begin(name)
            return self.reply(201, {"files": {"local": {"name": name, "path": name, "origin": "local"}}, "done": True})
        if self.command == "POST" and path.startswith("/api/files/local/"):
            name, order = path.removeprefix("/api/files/local/"), json.loads(body)
            if name not in s.files:
                return self.reply(404)
            if order.get("command") != "select":
                return self.reply(400)
            if s.word in ACTIVE or (order.get("print") and "ready" not in flags):
                return self.reply(409)
            s.file, s.done = name, None
            if order.get("print"):
                self.begin(name)
            if s.lose_start == "hang up":
                return self.connection.close()
            return self.reply(int(s.lose_start or 204))
        if self.command == "POST" and path == "/api/job":
            if json.loads(body).get("command") != "cancel" or s.word not in ACTIVE:
                return self.reply(409)
            s.word, s.done = "Operational", None
            return self.reply(204)
        return self.reply(404)

    def begin(self, name):
        s = self.server
        s.file, s.word, s.done, s.began = name, "Printing", 0.0, time.time()
        s.prints.append(name)

    do_GET = do_POST = handle_any


def server(port=0, key="sim-key", seconds=0):
    s = ThreadingHTTPServer(("127.0.0.1", port), _Fake)
    s.key, s.word, s.file, s.done, s.files, s.seconds, s.began = key, "Operational", None, None, {}, seconds, 0.0
    s.prints, s.calls, s.lose_start = [], [], None
    s.url = f"http://127.0.0.1:{s.server_port}"
    return s


@contextlib.contextmanager
def simulated_octoprint(key="sim-key"):
    s = server(key=key)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        yield s
    finally:
        s.shutdown()
        s.server_close()


if __name__ == "__main__":
    server(int(sys.argv[1]), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0).serve_forever()
