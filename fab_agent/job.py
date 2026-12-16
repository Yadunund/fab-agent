"""A sliced print job and the approval that lets it be sent.

A job is one `.gcode.3mf` from the slicer, identified by the sha256 of the file. Nothing is sent to
a printer without an approval recorded for that exact sha256, and the plate G-code's md5 is checked
against the md5 the slicer embedded, so the file approved is the file printed.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import threading
import time
import zipfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

PLATE_GCODE = "Metadata/plate_1.gcode"
PLATE_MD5 = "Metadata/plate_1.gcode.md5"
PLATE_PNG = "Metadata/plate_1.png"
DRAWN = ("part.glb", "before.glb", "after.glb", "both.glb",         # the review page's models, drawn from part.step and
         "before.failed", "after.failed", "both.failed")            # original_placed.step, and the marks of those that cannot be
LOCK_WAIT_S = 120           # longer than any upload should take


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _replace(path: Path, data: dict) -> None:
    """Write a JSON file in one step, so that nobody reads half of it."""
    part = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}")
    part.write_text(json.dumps(data, indent=2))
    part.replace(path)


def _plain(name: str) -> str:
    """A name as a file name; two printers never share one."""
    plain = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    return plain if plain == name else f"{plain}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"


class _Lock:
    def __init__(self):
        self.thread, self.depth, self.file = threading.RLock(), 0, None


_LOCKS: dict[str, _Lock] = {}
_LOCKS_GUARD = threading.Lock()


@dataclass
class Job:
    path: Path
    sha256: str
    md5: str
    name: str

    @classmethod
    def load(cls, path: Path) -> "Job":
        with zipfile.ZipFile(path) as z:
            gcode = z.read(PLATE_GCODE)
            embedded = z.read(PLATE_MD5).decode().strip().lower()
        actual = hashlib.md5(gcode).hexdigest()
        if actual != embedded:
            raise ValueError(f"{path.name}: plate G-code md5 {actual} does not match embedded {embedded}")
        return cls(path=path, sha256=sha256_of(path), md5=actual, name=path.name)

    def gcode(self) -> str:
        with zipfile.ZipFile(self.path) as z:
            return z.read(PLATE_GCODE).decode()

    def rewritten(self, dst: Path, edit) -> "Job":
        """A copy of the job at `dst` whose plate G-code is `edit(gcode)`, with the embedded md5 matching the new G-code.

        For tests and the bench. The copy is a new job with its own hash: no approval carries over, and it is checked like any other."""
        with zipfile.ZipFile(self.path) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
            gcode = edit(zin.read(PLATE_GCODE).decode()).encode()
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == PLATE_GCODE:
                    data = gcode
                elif item.filename == PLATE_MD5:
                    data = hashlib.md5(gcode).hexdigest().upper().encode()
                zout.writestr(item, data)
        return Job.load(dst)

    def has_brim(self) -> bool:
        return re.search(r"^;\s*(?:FEATURE|TYPE):\s*(?:Brim|Skirt/Brim)\s*$", self.gcode(), re.M | re.I) is not None

    def preview_png(self) -> bytes | None:
        with zipfile.ZipFile(self.path) as z:
            return z.read(PLATE_PNG) if PLATE_PNG in z.namelist() else None

    def estimates(self) -> dict:
        with zipfile.ZipFile(self.path) as z:
            info = z.read("Metadata/slice_info.config").decode()
        get = lambda k: (m.group(1) if (m := re.search(rf'key="{k}" value="([^"]*)"', info)) else None)
        seconds = get("prediction")
        return {"print_time_min": round(int(seconds) / 60, 1) if seconds else None,
                "filament_g": float(get("weight")) if get("weight") else None}

    def settings(self) -> dict:
        keys = ["printer_model", "filament_settings_id", "print_settings_id", "filament_type", "layer_height",
                "curr_bed_type", "wall_loops", "sparse_infill_density", "xy_hole_compensation", "nozzle_diameter",
                "printable_area"]
        g = self.gcode()
        out = {}
        for k in keys:
            m = re.search(rf"^; {re.escape(k)} = (.*)$", g, re.M)
            out[k] = m.group(1).strip().strip('"') if m else None
        return out


@dataclass
class Approval:
    sha256: str
    md5: str
    approved_by: str
    approved_at: str
    via: str
    printer: str | None = None      # the only printer it may be sent to
    used_at: str | None = None      # when the job was started; an approval starts one print


class JobStore:
    """Jobs live in <root>/<sha256>/ with the job file, its check report and its approval."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def add(self, path: Path) -> Job:
        job = Job.load(path)
        d = self.root / job.sha256
        d.mkdir(exist_ok=True)
        dest = d / job.name
        if not dest.exists():
            shutil.copy2(path, dest)
        return Job.load(dest)

    def get(self, sha256: str) -> Job:
        d = self.root / sha256
        files = sorted(d.glob("*.gcode.3mf"))
        if not files:
            raise KeyError(sha256)
        return Job.load(files[0])

    def jobs(self) -> list[Job]:
        return [self.get(d.name) for d in sorted(self.root.iterdir()) if d.is_dir() and any(d.glob("*.gcode.3mf"))]

    def save_report(self, job: Job, report: dict) -> None:
        (self.root / job.sha256 / "checks.json").write_text(json.dumps(report, indent=2))

    def report(self, job: Job) -> dict | None:
        p = self.root / job.sha256 / "checks.json"
        return json.loads(p.read_text()) if p.exists() else None

    def approve(self, job: Job, approved_by: str, via: str, printer: str) -> Approval:
        report = self.report(job)
        if not report or not report.get("passed"):
            raise PermissionError("a job is approved only after its checks pass")
        if report.get("sha256") != job.sha256:
            raise PermissionError("the check report belongs to another job")
        current = Job.load(job.path)
        if current.sha256 != job.sha256:
            raise PermissionError("job file changed since it was shown")
        a = Approval(sha256=job.sha256, md5=job.md5, approved_by=approved_by,
                     approved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), via=via,
                     printer=printer)
        self._write(a)
        return a

    def _write(self, a: Approval) -> None:
        _replace(self.root / a.sha256 / "approval.json", asdict(a))

    def use(self, a: Approval) -> None:
        """Marks the approval spent, so the same job needs a new one to print again."""
        self._write(replace(a, used_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))

    @contextlib.contextmanager
    def lock(self, printer: str):
        """One sender at a time for this printer, across threads and processes. The holder may take it again."""
        name = str((self.root / f".{_plain(printer)}.lock").resolve())
        busy = f"another job is being sent to {printer}; try again in a moment"
        with _LOCKS_GUARD:
            held = _LOCKS.setdefault(name, _Lock())
        if not held.thread.acquire(timeout=LOCK_WAIT_S):
            raise RuntimeError(busy)
        try:
            if held.depth == 0:
                held.file = open(name, "w")
                end = time.monotonic() + LOCK_WAIT_S
                while True:
                    try:
                        fcntl.flock(held.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() > end:
                            held.file.close()
                            raise RuntimeError(busy) from None
                        time.sleep(0.1)
            held.depth += 1
            try:
                yield
            finally:
                held.depth -= 1
                if held.depth == 0:
                    held.file.close()
        finally:
            held.thread.release()

    def mark_sent(self, printer: str) -> None:
        _replace(self._sent(printer), {"at": time.time()})

    def clear_sent(self, printer: str) -> None:
        self._sent(printer).unlink(missing_ok=True)

    def seconds_since_sent(self, printer: str) -> float:
        try:
            ago = time.time() - float(json.loads(self._sent(printer).read_text())["at"])
        except FileNotFoundError:
            return float("inf")
        except (ValueError, TypeError, KeyError):
            ago = -1.0
        if ago < 0:                                     # unreadable, or the clock was set back: count from now
            self.mark_sent(printer)
        return max(0.0, ago)

    def _sent(self, printer: str) -> Path:
        return self.root / f".{_plain(printer)}.sent.json"

    def withdraw(self, job: Job) -> None:
        (self.root / job.sha256 / "approval.json").unlink(missing_ok=True)

    def approval(self, job: Job) -> Approval | None:
        p = self.root / job.sha256 / "approval.json"
        if not p.exists():
            return None
        a = Approval(**json.loads(p.read_text()))
        return a if (a.sha256, a.md5) == (job.sha256, job.md5) else None
