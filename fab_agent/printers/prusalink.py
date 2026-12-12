"""Prusa printers on the local network, through PrusaLink: MK4, MK4S, MK3.9, XL, MINI, Core One.

  [printer.mk4]
  type = "prusalink"
  url = "http://192.168.1.60"
  password = "..."                  # Settings > Network > PrusaLink; the user is "maker"
  machine = "Prusa/Prusa MK4S 0.4 nozzle"
"""
from __future__ import annotations

from urllib.parse import quote

import httpx

from fab_agent.job import Approval, Job
from fab_agent.printers.base import Machine, Printer, State, Status
from fab_agent.printers.http import Http

# BUSY, ATTENTION and ERROR need a person or time; left out so they read as UNKNOWN and nothing is sent.
STATES = {"IDLE": State.IDLE, "READY": State.IDLE, "PRINTING": State.PRINTING, "PAUSED": State.PAUSED,
          "FINISHED": State.FINISHED, "STOPPED": State.FAILED}


class PrusaLink(Printer):
    options = ("url", "password", "user")

    def __init__(self, name: str, machine: Machine, url: str, password: str, user: str = "maker", timeout_s: float = 30):
        super().__init__(name, machine)
        self.http = Http(url, "PrusaLink", auth=httpx.DigestAuth(user, password), timeout_s=timeout_s,
                         says={401: "PrusaLink refused the password", 409: "the printer is busy, or the file is in use"})

    @classmethod
    def from_config(cls, name: str, config: dict, machine: Machine) -> "PrusaLink":
        missing = [k for k in ("url", "password") if not config.get(k)]
        if missing:
            raise RuntimeError(f"[printer.{name}] in printers.toml needs {', '.join(missing)}")
        return cls(name, machine, config["url"], config["password"], config.get("user", "maker"))

    def status(self) -> Status:
        d = self.http.json("/api/v1/status")
        word, info = d.get("printer", {}).get("state"), d.get("job") or {}
        file = (self.http.json("/api/v1/job").get("file") or {}) if info else {}
        left = info.get("time_remaining")
        return Status(STATES.get(word, State.UNKNOWN), info.get("progress"), round(left / 60, 1) if left is not None else None,
                      file.get("display_name") or file.get("name"),
                      f"the printer reports {word}" if word in ("ERROR", "ATTENTION") else None, d)

    def upload(self, job: Job, remote: str) -> None:
        self.http.call("PUT", self._path(remote), content=job.gcode().encode(),
                   headers={"Overwrite": "?1", "Print-After-Upload": "?0", "Content-Type": "text/x.gcode"})

    def start(self, remote: str, approval: Approval) -> None:
        """PrusaLink has no checksum for a stored file, so `approval.md5` is not compared; `upload` sent the approved bytes."""
        self.http.call("POST", self._path(remote))

    def stop(self) -> None:
        job = self.http.json("/api/v1/job")
        if not job:
            raise RuntimeError("nothing is printing")
        self.http.call("DELETE", f"/api/v1/job/{job['id']}")

    def _path(self, remote: str) -> str:
        return "/api/v1/files/usb/" + quote(self.stored_name(remote), safe="")

    def stored_name(self, remote: str) -> str:
        return remote.removesuffix(".3mf")
