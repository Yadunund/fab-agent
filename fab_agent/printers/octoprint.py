"""Printers behind OctoPrint, through its REST interface (https://docs.octoprint.org/en/master/api/).

  [printer.ender]
  type = "octoprint"
  url = "http://192.168.1.80"           # with the port if it has one, for instance :5000
  api_key = "..."                       # OctoPrint: User Settings > API key, or Application Keys
  machine = "Creality/Creality Ender-3 V3 SE 0.4 nozzle"

The key's user needs the permissions STATUS, FILES_UPLOAD, FILES_DOWNLOAD, FILES_SELECT and PRINT.
OctoPrint adds its own scripts (Settings > GCODE Scripts) around every print; they are not part of the checked file.
"""

from __future__ import annotations

import hashlib
from urllib.parse import quote

from fab_agent.job import Approval, Job
from fab_agent.printers.base import Machine, Printer, PrinterRefused, State, Status
from fab_agent.printers.http import Http

KEY = "OctoPrint refused the API key, or its user lacks a permission"


class OctoPrint(Printer):
    options = ("url", "api_key")

    def __init__(self, name: str, machine: Machine, url: str, api_key: str, timeout_s: float = 30):
        super().__init__(name, machine)
        self.http = Http(url, "OctoPrint", {"X-Api-Key": api_key.strip()}, timeout_s=timeout_s, says={
            401: KEY, 403: KEY, 409: "the printer is not connected, is busy, or the file is in use"})

    @classmethod
    def from_config(cls, name: str, config: dict, machine: Machine) -> "OctoPrint":
        missing = [k for k in ("url", "api_key") if not config.get(k)]
        if missing:
            raise RuntimeError(f"[printer.{name}] in printers.toml needs {', '.join(missing)}")
        return cls(name, machine, config["url"], config["api_key"])

    def status(self) -> Status:
        job = self.http.json("/api/job")
        try:
            printer = self.http.json("/api/printer?exclude=temperature,sd")
        except PrinterRefused:
            if "job" not in job:
                raise
            printer = {}            # 409: OctoPrint runs, but has no working connection to the printer
        try:
            return self._read(printer.get("state") or {}, job)
        except (KeyError, TypeError, ValueError, AttributeError):
            raise self.http.stranger() from None

    @staticmethod
    def _read(now: dict, job: dict) -> Status:
        flags, word = now.get("flags") or {}, now.get("text") or job.get("state")
        progress = job.get("progress") or {}
        done, left = progress.get("completion"), progress.get("printTimeLeft")
        ended = False
        if flags.get("error") or flags.get("closedOrError") or not flags.get("operational"):
            state = State.UNKNOWN
        elif any(flags.get(k) for k in ("printing", "pausing", "cancelling", "resuming", "finishing")):
            state = State.PRINTING
        elif flags.get("paused"):
            state = State.PAUSED
        elif flags.get("ready") and word == "Operational":
            ended = done is not None and done >= 100
            state = State.FINISHED if ended else State.IDLE
        else:
            state = State.UNKNOWN
        active = state in (State.PRINTING, State.PAUSED)
        return Status(state, round(done, 1) if done is not None and (active or ended) else None,
                      round(left / 60, 1) if left is not None and active else None,
                      ((job.get("job") or {}).get("file") or {}).get("name"),
                      f"OctoPrint reports {job.get('error') or word}" if state is State.UNKNOWN else None, {"state": now, "job": job})

    def upload(self, job: Job, remote: str) -> None:
        name = self.stored_name(remote)
        r = self.http.call("POST", "/api/files/local", files={"file": (name, job.gcode().encode())},
                       data={"select": "false", "print": "false"})
        try:
            stored = r.json()["files"]["local"]["name"] if "files" in r.json() else r.json()["file"]["name"]
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("OctoPrint did not say what it stored") from None
        if stored != name:
            raise RuntimeError(f"OctoPrint stored the file as {stored!r}, not {name!r}")

    def start(self, remote: str, approval: Approval) -> None:
        name = quote(self.stored_name(remote), safe="")
        held = self.http.read_back(f"/downloads/files/local/{name}")
        if hashlib.md5(held).hexdigest() != approval.md5:
            raise PrinterRefused("the file in OctoPrint is not the approved one")
        self.http.call("POST", f"/api/files/local/{name}", json={"command": "select", "print": True})

    def stop(self) -> None:
        self.http.call("POST", "/api/job", json={"command": "cancel"})

    def stored_name(self, remote: str) -> str:
        return remote.removesuffix(".3mf")
