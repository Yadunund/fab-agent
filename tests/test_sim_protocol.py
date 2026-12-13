"""The printer client against the simulated A1: upload, guarded start, stop."""

import ftplib
import json
import socket
import ssl
import subprocess
import threading
import time
import zipfile
from pathlib import Path

import pytest

from fab_agent.printers.simulated_a1 import SimulatedA1

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / ".tools/cargo-target/release/bambu"
SERIAL, CODE = "0940000SMOKE01", "87654321"

pytestmark = pytest.mark.skipif(not CLIENT.exists(), reason="printer client not built")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def printer(tmp_path):
    with SimulatedA1(SERIAL, CODE, root=tmp_path) as sim:
        args = ["--ip", "127.0.0.1", "--serial", SERIAL, "--access-code", CODE, "--model", "a1",
                "--mqtt-port", str(sim.mqtt_port), "--ftps-port", str(sim.ftps_port)]
        yield args, tmp_path


def bambu(*args, timeout=60):
    return subprocess.run([str(CLIENT), *args], capture_output=True, text=True, timeout=timeout)


def test_status_upload_guard_start_stop(printer, sliced_probe):
    JOB = sliced_probe
    conn, store = printer
    status = json.loads(bambu("status", *conn, "--json").stdout)
    assert status["gcode_state"] == "IDLE"

    up = bambu("file", "upload", str(JOB), *conn)
    assert up.returncode == 0, up.stderr
    assert (store / "uploads" / JOB.name).read_bytes() == JOB.read_bytes()

    md5 = zipfile.ZipFile(JOB).read("Metadata/plate_1.gcode.md5").decode().strip()
    wrong = bambu("job", "start", f"/{JOB.name}", *conn, "--expect-md5", "0" * 32, "--confirm")
    assert wrong.returncode != 0 and "expected md5" in wrong.stderr
    assert json.loads(bambu("status", *conn, "--json").stdout)["gcode_state"] == "IDLE"

    start = bambu("job", "start", f"/{JOB.name}", *conn, "--expect-md5", md5, "--confirm", "--bed-type", "textured_plate")
    assert start.returncode == 0, start.stderr
    state = json.loads(bambu("status", *conn, "--json").stdout)
    assert state["gcode_state"] == "RUNNING" and state["gcode_file"].endswith(JOB.name)

    stop = bambu("job", "stop", *conn, "--confirm")
    assert stop.returncode == 0, stop.stderr


def test_a_wrong_access_code_is_refused_on_both_ports(printer):
    conn, _ = printer
    at = conn.index("--access-code") + 1
    wrong = [*conn[:at], "00000000", *conn[at + 1:]]
    assert bambu("status", *wrong).returncode != 0
    assert bambu("file", "ls", *wrong).returncode != 0


def test_files_come_back_as_stored_and_are_listed_and_deleted(printer, tmp_path):
    conn, store = printer
    blob = tmp_path / "blob.bin"
    blob.write_bytes(bytes(range(256)) * 4000 + b"\r\n\r\n\x00")
    assert bambu("file", "upload", str(blob), *conn).returncode == 0
    assert (store / "uploads" / "blob.bin").read_bytes() == blob.read_bytes()
    assert "blob.bin" in bambu("file", "ls", *conn).stdout
    back = tmp_path / "back.bin"
    assert bambu("file", "download", "/blob.bin", "--out", str(back), *conn).returncode == 0
    assert back.read_bytes() == blob.read_bytes()
    assert bambu("file", "rm", "/blob.bin", *conn, "--confirm").returncode == 0
    assert not (store / "uploads" / "blob.bin").exists()


def test_a_print_runs_to_finish_and_a_second_start_while_printing_is_refused(tmp_path, sliced_probe):
    md5 = zipfile.ZipFile(sliced_probe).read("Metadata/plate_1.gcode.md5").decode().strip()
    with SimulatedA1(SERIAL, CODE, root=tmp_path, print_s=3, tick_s=0.2) as sim:
        conn = ["--ip", "127.0.0.1", "--serial", SERIAL, "--access-code", CODE, "--model", "a1",
                "--mqtt-port", str(sim.mqtt_port), "--ftps-port", str(sim.ftps_port)]
        assert bambu("file", "upload", str(sliced_probe), *conn).returncode == 0
        start = ["job", "start", f"/{sliced_probe.name}", *conn, "--expect-md5", md5, "--confirm"]
        assert bambu(*start).returncode == 0
        busy = bambu(*start)
        assert busy.returncode == 5, busy.stderr
        seen = set()
        end = time.time() + 15
        while time.time() < end:
            state = json.loads(bambu("status", *conn, "--json").stdout)
            seen.add(state["gcode_state"])
            if state["gcode_state"] == "FINISH":
                break
            time.sleep(0.3)
        assert state["gcode_state"] == "FINISH" and state["mc_percent"] == 100 and "RUNNING" in seen


def test_several_clients_at_once_and_a_clean_shutdown(tmp_path):
    with SimulatedA1(SERIAL, CODE, root=tmp_path) as sim:
        conn = ["--ip", "127.0.0.1", "--serial", SERIAL, "--access-code", CODE, "--model", "a1",
                "--mqtt-port", str(sim.mqtt_port), "--ftps-port", str(sim.ftps_port)]
        runs = [subprocess.Popen([str(CLIENT), "status", *conn, "--json"], stdout=subprocess.PIPE) for _ in range(6)]
        assert all(json.loads(p.communicate()[0])["gcode_state"] == "IDLE" for p in runs)
        idle = subprocess.Popen([str(CLIENT), "status", *conn, "--watch", "--timeout", "30"], stdout=subprocess.DEVNULL)
        time.sleep(0.5)
    idle.kill()
    idle.wait()
    assert not [t for t in threading.enumerate() if t.name == "simulated-a1"]
    for port in (sim.mqtt_port, sim.ftps_port):
        with socket.socket() as s:
            assert s.connect_ex(("127.0.0.1", port)) != 0
    assert not Path(sim.tmp.name).exists()


def tls_client(port: int) -> ssl.SSLSocket:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    return ctx.wrap_socket(socket.create_connection(("127.0.0.1", port), 10))


def test_an_upload_that_breaks_off_is_not_kept(tmp_path):
    with SimulatedA1(SERIAL, CODE, root=tmp_path) as sim, tls_client(sim.ftps_port) as control:
        replies = control.makefile("r", newline="\r\n")

        def ask(line=""):
            if line:
                control.sendall(line.encode() + b"\r\n")
            return replies.readline()

        ask(), ask("USER bblp"), ask(f"PASS {CODE}")
        port = ftplib.parse229(ask("EPSV").strip(), ("127.0.0.1", 0))[1]
        control.sendall(b"STOR part.bin\r\n")
        data = tls_client(port)
        data.sendall(b"x" * 1_000_000)
        assert ask().startswith("150")
        data.close()                            # no TLS close: the client is gone
        assert ask().startswith("426")
        assert not list((tmp_path / "uploads").iterdir())
        assert ask("DELE part.bin").startswith("550")


def test_malformed_commands_are_answered_and_the_connection_stays_up(tmp_path):
    def text(s: str) -> bytes:
        return len(s).to_bytes(2, "big") + s.encode()

    def packet(kind: int, body: bytes) -> bytes:
        size, rest = bytearray(), len(body)
        while rest > 127:
            size.append(rest % 128 | 0x80)
            rest //= 128
        return bytes([kind, *size, rest]) + body

    with SimulatedA1(SERIAL, CODE, root=tmp_path) as sim, tls_client(sim.mqtt_port) as c:
        c.sendall(packet(0x10, text("MQTT") + bytes([4, 0xC2, 0, 60]) + text("t") + text("bblp") + text(CODE)))
        assert c.recv(4) == bytes([0x20, 2, 0, 0])
        for body in ([1], "x", {"print": {"command": "project_file", "param": "x"}}, {"print": {"command": "project_file", "url": 5}},
                     {"print": {"command": "print_speed", "param": "abc"}}):
            c.sendall(packet(0x30, text(sim.request) + json.dumps(body).encode()))
        got = b""
        while got.count(b'"result": "fail"') < 3:
            chunk = c.recv(4096)
            assert chunk, "connection closed"
            got += chunk


def test_the_simulated_printer_never_uses_another_address():
    from fab_agent.printers.bambu import simulated_a1
    with pytest.raises(ValueError, match="127.0.0.1 only"), simulated_a1(ip="10.0.0.9"):
        pass
