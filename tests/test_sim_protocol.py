"""The printer client against the mock A1: upload, guarded start, stop."""

import json
import socket
import subprocess
import time
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / ".tools/bin/fakebambu"
CLIENT = ROOT / ".tools/cargo-target/release/bambu"
SERIAL, CODE = "0940000SMOKE01", "87654321"

pytestmark = pytest.mark.skipif(not (MOCK.exists() and CLIENT.exists()), reason="mock printer or client not built")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def printer(tmp_path):
    mqtt, ftp, preview, passive = free_port(), free_port(), free_port(), 51000 + free_port() % 1000
    proc = subprocess.Popen([str(MOCK), "-model", "a1", "-serial", SERIAL, "-access-code", CODE,
                             "-mqtt-port", str(mqtt), "-ftp-port", str(ftp), "-preview-port", str(preview),
                             "-ftp-passive-port-start", str(passive), "-no-discovery", "-interface", "127.0.0.1",
                             "-data-dir", str(tmp_path), "-log-level", "warn"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", mqtt), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    args = ["--ip", "127.0.0.1", "--serial", SERIAL, "--access-code", CODE, "--model", "a1",
            "--mqtt-port", str(mqtt), "--ftps-port", str(ftp)]
    yield args, tmp_path
    proc.terminate()
    proc.wait(timeout=10)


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
