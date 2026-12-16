"""Bambu Lab printers over the local network, through the bambu-rs client. Needs LAN Only and Developer Mode."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

from fab_agent.job import Approval, Job
from fab_agent.printers.base import Machine, Material, Printer, PrinterRefused, State, Status
from fab_agent.printers.simulated_a1 import HOST, SimulatedA1

ROOT = Path(__file__).resolve().parents[2]
CLIENT = ROOT / ".tools/cargo-target/release/bambu"

PROFILES = ROOT / "external/orca-profiles/resources/profiles/BBL"
PLATE = "Textured PEI Plate"
A1 = Machine(
    name="Bambu Lab A1",
    bed=((0.0, 0.0), (256.0, 0.0), (256.0, 256.0), (0.0, 256.0)),
    height=256.0,
    # from the 0.4 mm profile's own start and end sequences: purge chute X -48, wiper Y 262.5 at Z -1.01, park X 267
    travel={"X": (-50.0, 268.0), "Y": (-5.0, 263.0), "Z": (-2.0, 262.0)},
    nozzle_mm=0.4,
    materials={"PLA": Material(PROFILES / "filament/Bambu PLA Basic @BBL A1.json", "PLA", 230, 65, PLATE),
               "PETG": Material(PROFILES / "filament/Bambu PETG HF @BBL A1.json", "PETG", 270, 80, PLATE),
               "TPU": Material(PROFILES / "filament/Bambu TPU 95A HF @BBL A1.json", "TPU", 250, 45, PLATE)},
    profile=PROFILES / "machine/Bambu Lab A1 0.4 nozzle.json",
    processes={"draft": PROFILES / "process/0.28mm Extra Draft @BBL A1.json",
               "standard": PROFILES / "process/0.20mm Standard @BBL A1.json",
               "fine": PROFILES / "process/0.12mm Fine @BBL A1.json"},
)

REFUSALS = {3, 5, 8}        # the client's exit codes for: wrong file or input, printer busy, printer said no
STATES = {"IDLE": State.IDLE, "FINISH": State.FINISHED, "FAILED": State.FAILED, "PAUSE": State.PAUSED,
          "RUNNING": State.PRINTING, "PREPARE": State.PRINTING, "SLICING": State.PRINTING}


def _number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class BambuLan(Printer):
    """The network side every Bambu Lab model shares. A model sets `machine`, `model` and `plate`."""

    options = ("ip", "serial", "access_code", "access_code_env")
    model: str              # the client's name for the model
    plate: str              # the client's name for the build plate

    def __init__(self, name: str, ip: str, serial: str, access_code: str, mqtt_port: int = 8883, ftps_port: int = 990,
                 timeout_s: int = 90):
        super().__init__(name)
        self.ip, self.serial, self.access_code = ip, serial, access_code
        self.mqtt_port, self.ftps_port, self.timeout_s = mqtt_port, ftps_port, timeout_s

    @classmethod
    def from_config(cls, name: str, config: dict, machine: Machine) -> "BambuLan":
        code = config.get("access_code") or os.environ.get(config.get("access_code_env", ""))
        missing = [k for k, v in (("ip", config.get("ip")), ("serial", config.get("serial")), ("access_code", code)) if not v]
        if missing:
            raise RuntimeError(f"[printer.{name}] in printers.toml needs {', '.join(missing)}")
        printer = cls(name, config["ip"], config["serial"], code)
        printer.machine = machine               # the same model, with any limits set for this one
        return printer

    def _run(self, *args: str) -> str:
        cmd = [str(CLIENT), *args, "--ip", self.ip, "--serial", self.serial, "--access-code", self.access_code,
               "--model", self.model, "--mqtt-port", str(self.mqtt_port), "--ftps-port", str(self.ftps_port)]
        try:
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s)
        except FileNotFoundError:
            raise RuntimeError("the printer client is not built; run: pixi run setup") from None
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"the printer did not answer within {self.timeout_s} s") from None
        if run.returncode != 0:
            why = run.stderr.strip() or f"{args[0]} failed"
            raise PrinterRefused(why) if run.returncode in REFUSALS else RuntimeError(why)
        return run.stdout

    def status(self) -> Status:
        try:
            d = json.loads(self._run("status", "--json"))
        except ValueError:
            raise RuntimeError("the printer's answer could not be read") from None
        spool = d.get("filament") or {}             # a job prints from the external spool, so a tray of the AMS says nothing about it
        return Status(STATES.get(d.get("gcode_state"), State.UNKNOWN), d.get("mc_percent"),
                      d.get("remaining_time_min", d.get("mc_remaining_time")), d.get("subtask_name") or d.get("gcode_file"),
                      str(d["print_error"]) if d.get("print_error") else None, d,
                      material=spool.get("material") if spool.get("location") == "external" else None, nozzle_mm=_number(d.get("nozzle_diameter")))

    def snapshot(self, out: Path) -> None:
        self._run("camera", "snapshot", "--out", str(out))
        if not out.exists() or not out.stat().st_size:
            raise RuntimeError("the printer's camera sent no picture")

    def upload(self, job: Job, remote: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._run("file", "upload", str(shutil.copy2(job.path, Path(tmp) / remote)))

    def start(self, remote: str, approval: Approval) -> None:
        self._run("job", "start", f"/{remote}", "--expect-md5", approval.md5, "--confirm", "--bed-type", self.plate)

    def stop(self) -> None:
        self._run("job", "stop", "--confirm")


class BambuA1(BambuLan):
    machine = A1
    model = "a1"
    plate = "textured_plate"


SIMULATED_A1 = {"ip": "127.0.0.1", "serial": "0940000MOCK0001", "access_code": "12345678", "mqtt_port": 18883,
                "ftps_port": 19990}


@contextlib.contextmanager
def simulated_a1(**changes):
    """A simulated A1 on this machine while the block runs. One that already answers on the port is used as it is, so that
    `fab status` sees the print that `fab serve` started."""
    c = SIMULATED_A1 | changes
    if c["ip"] != HOST:
        raise ValueError(f"the simulated A1 runs on {HOST} only, not {c['ip']}")

    def up() -> bool:
        with socket.socket() as s:
            return c["mqtt_port"] != 0 and s.connect_ex((c["ip"], c["mqtt_port"])) == 0

    if up():
        yield BambuA1("mock", **c)
        return
    with SimulatedA1(c["serial"], c["access_code"], mqtt_port=c["mqtt_port"], ftps_port=c["ftps_port"]) as sim:
        yield BambuA1("mock", **c | {"mqtt_port": sim.mqtt_port, "ftps_port": sim.ftps_port})


@contextlib.contextmanager
def isolated_simulated_a1(print_s: float = 120.0, tick_s: float = 1.0):
    """A simulated A1 on free ports that only this process uses. Yields the driver connected to it and the simulator, whose
    `files` hold what the printer received; both are gone when the block ends."""
    s = SIMULATED_A1
    with SimulatedA1(s["serial"], s["access_code"], mqtt_port=0, ftps_port=0, print_s=print_s, tick_s=tick_s) as sim:
        yield BambuA1("mock", **s | {"mqtt_port": sim.mqtt_port, "ftps_port": sim.ftps_port}), sim
