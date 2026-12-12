"""The printer contract: status, send an approved job, stop.

The same code drives the mock A1 and the real one; only the target differs. A job is started only
when an approval exists for its exact sha256 and md5, and the start asks the printer client to
refuse unless the file on the printer has the approved plate md5.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from fab_agent.job import Job, JobStore

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / ".tools/cargo-target/release/bambu"
CONFIG = ROOT / "printers.toml"
READY_STATES = {"IDLE", "FINISH", "FAILED"}


@dataclass(frozen=True)
class Target:
    name: str
    ip: str
    serial: str
    access_code: str
    model: str = "a1"
    mqtt_port: int = 8883
    ftps_port: int = 990

    def args(self) -> list[str]:
        return ["--ip", self.ip, "--serial", self.serial, "--access-code", self.access_code, "--model", self.model,
                "--mqtt-port", str(self.mqtt_port), "--ftps-port", str(self.ftps_port)]


MOCK = Target(name="mock", ip="127.0.0.1", serial="0940000MOCK0001", access_code="12345678",
              mqtt_port=18883, ftps_port=19990)


def target(name: str, config: Path = CONFIG) -> Target:
    """`mock`, or a named printer from printers.toml (kept out of git: it holds the LAN access code)."""
    if name == "mock":
        return MOCK
    if not config.exists():
        raise RuntimeError("no printers.toml: copy printers.example.toml to printers.toml and fill it in")
    entry = tomllib.loads(config.read_text()).get("printer", {}).get(name)
    if entry is None:
        raise RuntimeError(f"printers.toml has no [printer.{name}]")
    code = entry.get("access_code") or os.environ[entry["access_code_env"]]
    return Target(name=name, ip=entry["ip"], serial=entry["serial"], access_code=code, model=entry.get("model", "a1"))


@contextlib.contextmanager
def mock_running():
    """The mock A1 on this machine while the block runs; one that is already up, or not built, is left as it is."""
    exe = ROOT / ".tools/bin/fakebambu"
    with socket.socket() as s:
        up = s.connect_ex((MOCK.ip, MOCK.mqtt_port)) == 0
    if up or not exe.exists():
        yield
        return
    with tempfile.TemporaryDirectory() as data:
        proc = subprocess.Popen([str(exe), "-model", MOCK.model, "-serial", MOCK.serial, "-access-code", MOCK.access_code,
                                 "-mqtt-port", str(MOCK.mqtt_port), "-ftp-port", str(MOCK.ftps_port), "-preview-port", "16000",
                                 "-ftp-passive-port-start", "51000", "-no-discovery", "-interface", MOCK.ip,
                                 "-data-dir", data, "-log-level", "warn"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                with socket.socket() as s:
                    if s.connect_ex((MOCK.ip, MOCK.mqtt_port)) == 0:
                        break
                time.sleep(0.1)
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=10)


class SendRefused(RuntimeError):
    pass


class Printer:
    def __init__(self, tgt: Target, client: Path = CLIENT, timeout_s: int = 90):
        self.target = tgt
        self.client = client
        self.timeout_s = timeout_s

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(self.client), *args, *self.target.args()], capture_output=True, text=True,
                              timeout=self.timeout_s)

    def status(self) -> dict:
        run = self._run("status", "--json")
        if run.returncode != 0:
            raise RuntimeError(run.stderr.strip() or "status failed")
        return json.loads(run.stdout)

    def send(self, job: Job, store: JobStore, bed_type: str = "textured_plate") -> dict:
        approval = store.approval(job)
        if approval is None:
            raise SendRefused(f"no approval recorded for {job.sha256}")
        if Job.load(job.path).sha256 != approval.sha256:
            raise SendRefused("job file changed after approval")
        state = self.status().get("gcode_state")
        if state not in READY_STATES:
            raise SendRefused(f"printer is {state}; a job is sent only when it is idle or finished")
        # one remote name per job, so a different job can never replace a file mid-print
        remote_name = f"{job.sha256[:12]}-{job.name}"
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / remote_name
            shutil.copy2(job.path, staged)
            up = self._run("file", "upload", str(staged))
        if up.returncode != 0:
            raise SendRefused(f"upload failed: {up.stderr.strip()}")
        start = self._run("job", "start", f"/{remote_name}", "--expect-md5", approval.md5, "--confirm", "--bed-type", bed_type)
        if start.returncode != 0:
            raise SendRefused(f"start refused: {start.stderr.strip()}")
        return {"sha256": job.sha256, "md5": approval.md5, "remote": f"/{remote_name}", "client": start.stdout.strip()}

    def stop(self) -> None:
        run = self._run("job", "stop", "--confirm")
        if run.returncode != 0:
            raise RuntimeError(run.stderr.strip() or "stop failed")
