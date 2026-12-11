"""A sliced print job and the approval that lets it be sent.

A job is one `.gcode.3mf` from the slicer, identified by the sha256 of the file. Nothing is sent to
a printer without an approval recorded for that exact sha256, and the plate G-code's md5 is checked
against the md5 the slicer embedded, so the file approved is the file printed.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

PLATE_GCODE = "Metadata/plate_1.gcode"
PLATE_MD5 = "Metadata/plate_1.gcode.md5"
PLATE_PNG = "Metadata/plate_1.png"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
                "curr_bed_type", "wall_loops", "sparse_infill_density", "xy_hole_compensation"]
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

    def approve(self, job: Job, approved_by: str, via: str) -> Approval:
        report = self.report(job)
        if not report or not report.get("passed"):
            raise PermissionError("a job is approved only after its checks pass")
        current = Job.load(job.path)
        if current.sha256 != job.sha256:
            raise PermissionError("job file changed since it was shown")
        a = Approval(sha256=job.sha256, md5=job.md5, approved_by=approved_by,
                     approved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), via=via)
        (self.root / job.sha256 / "approval.json").write_text(json.dumps(asdict(a), indent=2))
        return a

    def approval(self, job: Job) -> Approval | None:
        p = self.root / job.sha256 / "approval.json"
        if not p.exists():
            return None
        a = Approval(**json.loads(p.read_text()))
        return a if (a.sha256, a.md5) == (job.sha256, job.md5) else None
