"""A simulated Bambu Lab A1 on this machine: MQTT 3.1.1 over TLS and implicit-TLS FTPS, in this process.

The bambu-rs client takes it for an A1 in LAN Only mode. The TLS certificate is self-signed and made with the `openssl`
command each time the printer starts. Files sent over FTPS are kept byte for byte in a temporary folder.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import posixpath
import socket
import socketserver
import ssl
import struct
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

HOST = "127.0.0.1"          # the only address it serves: nothing else on the network can reach it
USER = "bblp"
BUSY = ("PREPARE", "RUNNING", "PAUSE", "SLICING")


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = False
    block_on_close = True

    def __init__(self, sim, port, handler):
        self.sim = sim
        super().__init__((HOST, port), handler)

    def get_request(self):
        conn, addr = super().get_request()
        tls = self.sim.tls.wrap_socket(conn, server_side=True, do_handshake_on_connect=False)
        self.sim.live.add(tls)
        return tls, addr

    def handle_error(self, request, client_address):
        pass                    # a client that drops mid-handshake or mid-transfer is not an error here


class _Conn(socketserver.StreamRequestHandler):
    def setup(self):
        self.sim, self.lock = self.server.sim, threading.Lock()
        try:
            self.request.settimeout(10)
            self.request.do_handshake()
            self.request.settimeout(None)
            self.request.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", 5, 0))
        except BaseException:
            self.finish()
            raise
        super().setup()

    def finish(self):
        self.sim.live.discard(self.request)
        with contextlib.suppress(OSError, AttributeError):
            super().finish()
        self.request.close()

    def send(self, data: bytes):
        with self.lock:
            self.request.sendall(data)


class _Mqtt(_Conn):
    """The broker: CONNECT with the access code, SUBSCRIBE to the report topic, PUBLISH requests at QoS 0 or 1."""

    def handle(self):
        try:
            while head := self.rfile.read(1):
                size, shift = 0, 0
                while (byte := self.rfile.read(1)[0]) & 0x80:
                    size |= (byte & 0x7F) << shift
                    shift += 7
                size |= byte << shift
                if not self.packet(head[0], self.rfile.read(size)):
                    return
        finally:
            self.sim.subscribers.discard(self)

    @staticmethod
    def field(body: bytes, at: int) -> tuple[bytes, int]:
        n = int.from_bytes(body[at:at + 2], "big")
        return body[at + 2:at + 2 + n], at + 2 + n

    def packet(self, head: int, body: bytes) -> bool:
        kind = head >> 4
        if kind == 1:                                   # CONNECT
            _, at = self.field(body, 0)
            flags = body[at + 1]
            _, at = self.field(body, at + 4)
            if flags & 4:                               # a will: topic, then message
                _, at = self.field(body, at)
                _, at = self.field(body, at)
            user = password = b""
            if flags & 0x80:
                user, at = self.field(body, at)
            if flags & 0x40:
                password, at = self.field(body, at)
            ok = user.decode() == USER and password.decode() == self.sim.access_code
            self.send(bytes([0x20, 2, 0, 0 if ok else 5]))
            return ok
        if kind == 8:                                   # SUBSCRIBE
            at, topics = 2, []
            while at < len(body):
                topic, at = self.field(body, at)
                topics.append(topic.decode())
                at += 1
            if self.sim.report in topics:
                self.sim.subscribers.add(self)
            self.send(bytes([0x90, 2 + len(topics)]) + body[:2] + bytes(0 if t == self.sim.report else 0x80 for t in topics))
        elif kind == 3:                                 # PUBLISH
            topic, at = self.field(body, 0)
            if head >> 1 & 3:
                self.send(bytes([0x40, 2]) + body[at:at + 2])
                at += 2
            if topic.decode() == self.sim.request:
                with contextlib.suppress(ValueError):
                    self.sim.handle_request(self, json.loads(body[at:]))
        elif kind == 12:                                # PINGREQ
            self.send(b"\xC0\x00")
        return kind != 14

    def publish(self, message: dict):
        topic = self.sim.report.encode()
        body = len(topic).to_bytes(2, "big") + topic + json.dumps(message).encode()
        size, rest = bytearray(), len(body)
        while True:
            size.append(rest % 128 | (0x80 if rest > 127 else 0))
            rest //= 128
            if not rest:
                break
        try:
            self.send(b"\x30" + size + body)
        except OSError:                         # gone, or not reading: it must not hold up the others
            self.sim.subscribers.discard(self)
            with contextlib.suppress(OSError):
                self.request.shutdown(socket.SHUT_RDWR)


class _Ftps(_Conn):
    """The file store: USER and PASS with the access code, passive transfers over TLS, files under one folder."""

    def handle(self):
        self.authed, self.cwd, self.passive, self.user = False, "/", None, ""
        self.reply("220 bblp ready")
        try:
            while line := self.rfile.readline():
                verb, _, arg = line.decode(errors="replace").strip().partition(" ")
                if not self.command(verb.upper(), arg):
                    return
        finally:
            self.drop_listener()

    def reply(self, text: str):
        self.send(text.encode() + b"\r\n")

    def where(self, arg: str) -> tuple[str, Path]:
        path = posixpath.normpath(posixpath.join(self.cwd, arg or "."))
        return path, self.sim.files / path.lstrip("/")

    def command(self, verb: str, arg: str) -> bool:
        if verb == "USER":
            self.user = arg
            self.reply("331 password please")
        elif verb == "PASS":
            self.authed = self.user == USER and arg == self.sim.access_code
            self.reply("230 logged in" if self.authed else "530 login incorrect")
        elif verb == "QUIT":
            self.reply("221 bye")
            return False
        elif not self.authed:
            self.reply("530 log in first")
        elif verb in ("TYPE", "PBSZ", "PROT", "OPTS", "NOOP"):
            self.reply("200 ok")
        elif verb == "PWD":
            self.reply(f'257 "{self.cwd}"')
        elif verb == "CWD":
            path, folder = self.where(arg)
            self.cwd = path if folder.is_dir() else self.cwd
            self.reply("250 ok" if folder.is_dir() else "550 no such folder")
        elif verb in ("PASV", "EPSV"):
            self.listen(verb == "EPSV")
        elif verb == "SIZE":
            f = self.where(arg)[1]
            self.reply(f"213 {f.stat().st_size}" if f.is_file() else "550 no such file")
        elif verb == "DELE":
            f = self.where(arg)[1]
            found = f.is_file()
            if found:
                f.unlink()
            self.reply("250 deleted" if found else "550 no such file")
        elif verb in ("LIST", "NLST", "STOR", "RETR"):
            if not self.passive:
                self.reply("425 use PASV first")
            else:
                self.transfer(verb, self.where(arg)[1])
        else:
            self.reply("502 not supported")
        return True

    def drop_listener(self):
        if self.passive:
            self.sim.live.discard(self.passive)
            self.passive.close()
            self.passive = None

    def listen(self, extended: bool):
        self.drop_listener()
        self.passive = socket.socket()
        self.passive.bind((HOST, 0))
        self.passive.listen(1)
        self.passive.settimeout(10)
        self.sim.live.add(self.passive)
        port = self.passive.getsockname()[1]
        if extended:
            self.reply(f"229 Entering Extended Passive Mode (|||{port}|)")
        else:
            self.reply(f"227 Entering Passive Mode ({HOST.replace('.', ',')},{port >> 8},{port & 255})")

    def transfer(self, verb: str, f: Path):
        if verb in ("LIST", "NLST"):
            ok = f.is_dir()
        else:
            ok = f.is_file() if verb == "RETR" else f.parent.is_dir() and not f.is_dir()
        if not ok:
            return self.reply("550 cannot use that path")
        self.reply("150 go ahead")
        listener = self.passive
        try:
            conn, _ = listener.accept()
            conn.settimeout(10)
            data = self.sim.tls.wrap_socket(conn, server_side=True, suppress_ragged_eofs=False)
        finally:
            self.drop_listener()
        self.sim.live.add(data)
        try:
            if verb == "RETR":
                with f.open("rb") as src:
                    while chunk := src.read(65536):
                        data.sendall(chunk)
            elif verb == "STOR":
                part = f.with_name(f".{f.name}.{threading.get_ident()}")
                try:
                    with part.open("wb") as out:
                        while chunk := data.recv(65536):        # raises when the client drops without closing TLS
                            out.write(chunk)
                    os.replace(part, f)
                finally:
                    part.unlink(missing_ok=True)
            else:
                data.sendall("".join(self.entry(verb, e) for e in sorted(f.iterdir()) if e.name[0] != ".").encode())
            with contextlib.suppress(OSError, ValueError):          # send close_notify before the socket closes
                data.settimeout(2)
                data.unwrap()
            self.reply("226 done")
        except OSError:
            self.reply("426 transfer failed")
        finally:
            self.sim.live.discard(data)
            data.close()

    @staticmethod
    def entry(verb: str, e: Path) -> str:
        if verb == "NLST":
            return e.name + "\r\n"
        st, when = e.stat(), time.strftime("%b %d %H:%M", time.localtime(e.stat().st_mtime))
        return f"{'d' if e.is_dir() else '-'}rw-r--r-- 1 {USER} {USER} {st.st_size} {when} {e.name}\r\n"


class SimulatedA1:
    """A printer that is idle until a verified project file starts it, then prints for `print_s` seconds.

    Use as a context manager; `mqtt_port` and `ftps_port` hold the ports actually bound (0 asks for a free one).
    Stored files are in `files`.
    """

    def __init__(self, serial: str, access_code: str, *, mqtt_port: int = 0, ftps_port: int = 0,
                 root: Path | None = None, print_s: float = 120.0, tick_s: float = 1.0):
        self.serial, self.access_code = serial, access_code
        self.report, self.request = f"device/{serial}/report", f"device/{serial}/request"
        self.mqtt_port, self.ftps_port, self.print_s, self.tick_s, self.root = mqtt_port, ftps_port, print_s, tick_s, root
        self.subscribers: set[_Mqtt] = set()
        self.live: set = set()              # open sockets, shut down on exit
        self.guard = threading.RLock()
        self.counter, self.ran_s = 0, 0.0
        self.stopping = threading.Event()
        self.threads: list[threading.Thread] = []
        self.servers: list[_Server] = []
        self.print = {"gcode_state": "IDLE", "print_error": 0, "mc_percent": 0, "mc_remaining_time": 0,
                      "subtask_name": "", "gcode_file": "", "spd_lvl": 2, "stg_cur": 0, "layer_num": 0,
                      "total_layer_num": 0, "nozzle_temper": 25.0, "nozzle_target_temper": 0.0, "bed_temper": 25.0,
                      "bed_target_temper": 0.0, "hms": [], "lights_report": [{"node": "chamber_light", "mode": "on"}]}

    def __enter__(self) -> SimulatedA1:
        self.tmp = tempfile.TemporaryDirectory(prefix="simulated-a1-")
        self.files = Path(self.root or self.tmp.name) / "uploads"
        self.files.mkdir(parents=True, exist_ok=True)
        try:
            self.tls = self.context(Path(self.tmp.name))
            for handler, name in ((_Mqtt, "mqtt_port"), (_Ftps, "ftps_port")):
                server = _Server(self, getattr(self, name), handler)
                setattr(self, name, server.server_address[1])
                self.servers.append(server)
                self.start(lambda server=server: server.serve_forever(0.05))
            self.start(self.advance)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        self.stopping.set()
        for server in self.servers:
            server.shutdown()
        for sock in self.live.copy():
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        for server in self.servers:
            server.server_close()
        for thread in self.threads:
            thread.join()
        self.servers, self.threads = [], []
        self.tmp.cleanup()

    def start(self, target):
        self.threads.append(threading.Thread(target=target, name="simulated-a1"))
        self.threads[-1].start()

    def context(self, folder: Path) -> ssl.SSLContext:
        key, cert = folder / "key.pem", folder / "cert.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
                        "-days", "2", "-subj", f"/CN={self.serial}", "-keyout", str(key), "-out", str(cert)],
                       check=True, capture_output=True)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        ctx.num_tickets = 0         # a client that closes with unread session tickets resets the connection and loses data
        return ctx

    def report_of(self, fields: dict, msg: int) -> dict:
        self.counter += 1
        return {"print": {**fields, "command": "push_status", "msg": msg, "sequence_id": str(self.counter)}}

    def change(self, fields: dict):
        """Apply `fields` to the printer and tell every subscriber."""
        with self.guard:
            self.print.update(fields)
            for subscriber in list(self.subscribers):
                subscriber.publish(self.report_of(fields, 1))

    def handle_request(self, who: _Mqtt, request):
        if not isinstance(request, dict):
            return
        for category, body in request.items():
            if not isinstance(body, dict):
                continue
            command, seq = body.get("command"), str(body.get("sequence_id", ""))
            with self.guard:
                if command == "pushall":
                    who.publish(self.report_of(self.print, 0))
                    continue
                try:
                    ok, reason, fields = self.execute(category, command, body)
                except (AttributeError, KeyError, TypeError, ValueError) as e:
                    ok, reason, fields = False, f"malformed command: {e!r}", {}
                answer = {"command": command, "sequence_id": seq, "param": body.get("param", ""), "reason": reason,
                          "result": "success" if ok else "fail"}
                if command == "get_version":
                    answer["module"] = [{"name": "ota", "sw_ver": "01.07.00.00", "hw_ver": "OTA"}]
                who.publish({category: answer})
                if fields:
                    self.change(fields)

    def execute(self, category: str, command: str, body: dict) -> tuple[bool, str, dict]:
        """The verdict, its reason and the fields that change."""
        state = self.print["gcode_state"]
        if category == "system" and command == "ledctrl":
            return True, "", {"lights_report": [{"node": body.get("led_node"), "mode": body.get("led_mode")}]}
        if category != "print":
            return True, "", {}
        if command in ("project_file", "gcode_file"):
            remote = body["url"].removeprefix("ftp://") if command == "project_file" else body.get("param", "")
            path = self.files / posixpath.normpath("/" + remote).lstrip("/")
            if state in BUSY:
                return False, "printer is busy", {}
            if not path.is_file():
                return False, f"no file {remote}", {}
            if command == "project_file" and (why := self.mismatch(path, body)):
                return False, why, {}
            self.ran_s = 0.0
            return True, "", {"gcode_state": "RUNNING", "subtask_name": body.get("subtask_name") or path.name,
                              "gcode_file": "/" + path.relative_to(self.files).as_posix(), "mc_percent": 0,
                              "mc_remaining_time": max(1, round(self.print_s / 60)), "print_error": 0,
                              **self.heat(220.0, 65.0)}
        if command == "stop":
            return True, "", self.ended("FAILED") if state in BUSY else {}
        if command in ("pause", "resume"):
            was, now = ("RUNNING", "PAUSE") if command == "pause" else ("PAUSE", "RUNNING")
            return (True, "", {"gcode_state": now}) if state == was else (False, f"not in {was}", {})
        if command == "print_speed":
            return True, "", {"spd_lvl": int(body.get("param") or 2)}
        if command == "clean_print_error":
            return True, "", {"print_error": 0}
        return True, "", {}

    @staticmethod
    def mismatch(path: Path, body: dict) -> str:
        """Why the stored file is not the one the command names, or an empty string."""
        try:
            with zipfile.ZipFile(path) as z:
                gcode = z.read(body["param"])
        except (KeyError, zipfile.BadZipFile):
            return f"{path.name} has no {body.get('param')}"
        want = str(body.get("md5", "")).lower()
        return "md5 does not match the file" if want and hashlib.md5(gcode).hexdigest() != want else ""

    @staticmethod
    def heat(nozzle: float, bed: float) -> dict:
        return {"nozzle_temper": nozzle, "nozzle_target_temper": nozzle if nozzle > 25 else 0.0,
                "bed_temper": bed, "bed_target_temper": bed if bed > 25 else 0.0}

    def ended(self, state: str) -> dict:
        return {"gcode_state": state, "mc_remaining_time": 0, **self.heat(25.0, 25.0)}

    def advance(self):
        """Move a running print forward one tick at a time, to FINISH."""
        while not self.stopping.wait(self.tick_s):
            with self.guard:
                if self.print["gcode_state"] == "RUNNING":
                    self.ran_s += self.tick_s
                    percent = min(100, int(100 * self.ran_s / self.print_s))
                    self.change({**self.ended("FINISH"), "mc_percent": 100} if percent >= 100 else
                                {"mc_percent": percent, "mc_remaining_time": round((self.print_s - self.ran_s) / 60)})
