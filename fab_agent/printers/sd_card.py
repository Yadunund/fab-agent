"""Any printer that prints from an SD card or USB stick: the approved job is written there and a person starts it.

  [printer.ender]
  type = "sd_card"
  folder = "/media/me/PRINTER"
  machine = "Creality/Creality Ender-3 V3 SE 0.4 nozzle"
  format = "gcode"                              # "gcode.3mf" for printers that want the packed file, as Bambu Lab's do
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from pathlib import Path

from fab_agent.job import Approval, Job
from fab_agent.printers.base import Machine, Printer, PrinterRefused, State, Status


class SdCard(Printer):
    options = ("folder", "format")
    starts_jobs = False

    def __init__(self, name: str, machine: Machine, folder: Path, format: str = "gcode"):
        super().__init__(name, machine)
        if format not in ("gcode", "gcode.3mf"):
            raise RuntimeError(f"[printer.{name}]: format is \"gcode\" or \"gcode.3mf\", not {format!r}")
        self.packed = format == "gcode.3mf"
        self.folder = Path(folder).expanduser()

    @classmethod
    def from_config(cls, name: str, config: dict, machine: Machine) -> "SdCard":
        if not config.get("folder"):
            raise RuntimeError(f"[printer.{name}] in printers.toml needs folder")
        return cls(name, machine, config["folder"], config.get("format", "gcode"))

    def status(self) -> Status:
        """Ready when the card is there; what the printer itself is doing cannot be known."""
        if not self.folder.is_dir():
            raise RuntimeError(f"{self.folder} is not there; insert the card")
        real = self.folder.resolve()
        if real.is_relative_to("/media") or real.is_relative_to("/run/media") or real.is_relative_to("/mnt"):
            if not any(p.is_mount() for p in (real, *real.parents) if p != Path("/")):
                raise RuntimeError(f"nothing is mounted at {self.folder}; insert the card")
        return Status(State.IDLE, details={"folder": str(self.folder)})

    def upload(self, job: Job, remote: str) -> None:
        try:
            with open(self.folder / self.stored_name(remote), "wb") as f:
                f.write(job.path.read_bytes() if self.packed else job.gcode().encode())
                f.flush()
                os.fsync(f.fileno())                                # on the card, not waiting in memory
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)      # so that `start` reads the card
        except OSError as err:
            raise RuntimeError(f"cannot write to {self.folder}: {err}") from None

    def start(self, remote: str, approval: Approval) -> None:
        """Checks the copy on the card; a person starts it at the printer."""
        try:
            held = self.folder / self.stored_name(remote)
            md5 = Job.load(held).md5 if self.packed else hashlib.md5(held.read_bytes()).hexdigest()
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as err:
            raise PrinterRefused(f"cannot read the card back: {err}") from None
        if md5 != approval.md5:
            raise PrinterRefused("the file on the card is not the approved one")

    def stop(self) -> None:
        raise RuntimeError("stop the print at the printer")

    def stored_name(self, remote: str) -> str:
        return remote if self.packed else remote.removesuffix(".3mf")
