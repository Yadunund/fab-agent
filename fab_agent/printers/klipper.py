"""Printers that run Klipper, through Moonraker's HTTP interface: Voron, Sovol, Qidi, Creality K1 and many others.

  [printer.voron]
  type = "klipper"
  url = "http://192.168.1.70:7125"
  machine = "Voron/Voron 2.4 350 0.4 nozzle"
  api_key = "..."                               # only if Moonraker asks for one
"""

from __future__ import annotations

import hashlib
from urllib.parse import quote

from fab_agent.job import Approval, Job
from fab_agent.printers.base import Machine, Printer, PrinterRefused, State, Status
from fab_agent.printers.http import Http

STATES = {"standby": State.IDLE, "printing": State.PRINTING, "paused": State.PAUSED, "complete": State.FINISHED,
          "cancelled": State.FAILED, "error": State.FAILED}


class Klipper(Printer):
    options = ("url", "api_key")

    def __init__(self, name: str, machine: Machine, url: str, api_key: str | None = None, timeout_s: float = 30):
        super().__init__(name, machine)
        self.http = Http(url, "Moonraker", {"X-Api-Key": api_key.strip()} if api_key else None, timeout_s=timeout_s,
                         says={401: "Moonraker refused the API key"})

    @classmethod
    def from_config(cls, name: str, config: dict, machine: Machine) -> "Klipper":
        if not config.get("url"):
            raise RuntimeError(f"[printer.{name}] in printers.toml needs url")
        return cls(name, machine, config["url"], config.get("api_key"))

    def status(self) -> Status:
        answer = self.http.json("/printer/objects/query?webhooks&print_stats&virtual_sdcard")
        try:
            return self._read(answer["result"]["status"])
        except (KeyError, TypeError, ValueError, AttributeError):
            raise self.http.stranger() from None

    @staticmethod
    def _read(d: dict) -> Status:
        hooks, job, card = d["webhooks"], d["print_stats"], d.get("virtual_sdcard", {})
        if hooks.get("state") != "ready":               # starting, shut down or in error: Klipper takes no commands
            return Status(State.UNKNOWN, error=hooks.get("state_message") or hooks.get("state"), details=d)
        state = STATES.get(job.get("state"), State.UNKNOWN)
        done = float(card["progress"]) if card.get("progress") is not None else None
        left = job["print_duration"] * (1 / done - 1) / 60 if state is State.PRINTING and done and job.get("print_duration") else None
        return Status(state, round(done * 100, 1) if done is not None else None, round(left, 1) if left is not None else None,
                      job.get("filename") or None, (job.get("message") or None) if job.get("state") == "error" else None, d)

    def upload(self, job: Job, remote: str) -> None:
        gcode = job.gcode().encode()
        self.http.call("POST", "/server/files/upload", files={"file": (self.stored_name(remote), gcode)},
                   data={"root": "gcodes", "print": "false", "checksum": hashlib.sha256(gcode).hexdigest()})

    def start(self, remote: str, approval: Approval) -> None:
        name = quote(self.stored_name(remote))
        if hashlib.md5(self.http.read_back(f"/server/files/gcodes/{name}")).hexdigest() != approval.md5:
            raise PrinterRefused("the file on the printer is not the approved one")
        self.http.call("POST", f"/printer/print/start?filename={name}")

    def stop(self) -> None:
        self.http.call("POST", "/printer/print/cancel")

    def stored_name(self, remote: str) -> str:
        return remote.removesuffix(".3mf")              # Klipper reads plain G-code
