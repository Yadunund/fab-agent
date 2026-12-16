"""What fab-agent needs from a 3D printer. Support a printer by describing its `Machine` and writing a `Printer`.

`Machine` is what the printer is: size, materials and their limits, slicer profiles. Slicing, the safety checks and
the design instructions read it. `Printer` is how to talk to it: four methods. Approval, the file's identity and the
printer's state are checked here, in `send`, which a driver cannot replace.
"""

from __future__ import annotations

import functools
import math
import re
import tempfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from fab_agent.job import Approval, Job, JobStore


class SendRefused(RuntimeError):
    """A job was not started; the message says why."""


class PrinterRefused(RuntimeError):
    """The printer itself answered no, so nothing started. Any other error leaves that open."""


class StartUnconfirmed(SendRefused):
    """The start was asked for and the answer lost: the printer may be printing. A person has to look."""


BED_PRESS_MM = 0.15         # some start sequences press the nozzle this far into the bed to wipe it
RESEND_S = 60               # a printer can take this long to report a job it has accepted


@dataclass(frozen=True)
class Material:
    profile: Path           # OrcaSlicer filament profile
    slicer_type: str        # `filament_type` the slicer writes into the G-code
    nozzle_max_c: float     # highest setpoint allowed in a job
    bed_max_c: float
    plate: str              # build plate, as OrcaSlicer names it: one this filament profile has a bed temperature for


@dataclass(frozen=True)
class Machine:
    """A printer model. `fab_agent.printers.orca.machine` builds one from any OrcaSlicer profile."""

    name: str                                       # `printer_model` the slicer writes into the G-code
    bed: tuple[tuple[float, float], ...]            # outline of the printable area in the printer's own coordinates, mm:
                                                    # the origin may be a corner or the centre, the shape may be round
    height: float                                   # mm
    travel: dict[str, tuple[float, float]]          # mm, per axis: where any move may go, start and end sequences included
    nozzle_mm: float
    materials: dict[str, Material]                  # by the name a person uses: PLA, PETG, ...; the first is the default
    profile: Path                                   # OrcaSlicer machine profile
    processes: dict[str, Path]                      # process profiles for draft, standard and fine
    nozzle_offset: tuple[float, float] = (0.0, 0.0) # mm: where the nozzle prints when the G-code says (0, 0)
    slicer_args: tuple[str, ...] = ()

    @functools.cached_property
    def bounds(self) -> tuple[float, float, float, float]:
        xs, ys = zip(*self.bed)
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def build_volume(self) -> tuple[float, float, float]:
        x0, y0, x1, y1 = self.bounds
        return x1 - x0, y1 - y0, self.height

    @functools.cached_property
    def bed_centre(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bounds
        return (x0 + x1) / 2, (y0 + y1) / 2

    def on_bed(self, x: float, y: float, margin: float = 0.05) -> bool:
        """Whether a point lies on the printable area, whatever its shape."""
        x0, y0, x1, y1 = self.bounds
        if self.round and math.hypot(x - (x0 + x1) / 2, y - (y0 + y1) / 2) < 0.98 * (x1 - x0) / 2:
            return True                                     # well inside, without walking the outline
        inside = False
        for (x0, y0), (x1, y1) in zip(self.bed, self.bed[1:] + self.bed[:1]):
            dx, dy = x1 - x0, y1 - y0
            t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / ((dx * dx + dy * dy) or 1.0)))
            if (x - x0 - t * dx) ** 2 + (y - y0 - t * dy) ** 2 <= margin ** 2:
                return True
            if (y0 > y) != (y1 > y) and x < x0 + (y - y0) / dy * dx:
                inside = not inside
        return inside

    def out_of_reach(self, x: float | None, y: float | None, z: float | None, margin: float = 0.05) -> str | None:
        """Why the nozzle may not be at this point, or None. A coordinate that is not known is None."""
        for axis, v in (("X", x), ("Y", y), ("Z", z)):
            if v is not None and not self.travel[axis][0] - margin <= v <= self.travel[axis][1] + margin:
                return f"{axis} {v:g}"
        if x is None or y is None:                          # it may be over the bed
            return f"Z {z:g} below the bed's surface, at an unknown place" if z is not None and z < -BED_PRESS_MM else None
        if self.round:
            cx, cy = self.bed_centre
            if math.hypot(x - cx, y - cy) > max(self.travel["X"][1] - cx, self.travel["Y"][1] - cy) + margin:
                return f"({x:g}, {y:g}) is beyond the arms"
        if z is not None and z < -max(margin, BED_PRESS_MM) and self.on_bed(x, y):
            return f"Z {z:g} is below the surface of the bed"
        return None

    @functools.cached_property
    def round(self) -> bool:
        """A round bed: an outline of many points, all equally far from its centre."""
        cx, cy = self.bed_centre
        far = [math.hypot(x - cx, y - cy) for x, y in self.bed]
        return len(far) > 8 and max(far) - min(far) < 0.02 * max(far)

    def set_bed_c(self, gcode: str, celsius: int) -> str:
        """The G-code with every bed setpoint (M140, M190) at `celsius`."""
        return re.sub(r"(?m)^(M1[49]0 S)\d+", rf"\g<1>{celsius}", gcode)

    def describe(self) -> str:
        w, d, h = self.build_volume
        area = f"round bed {w:g} mm across, {h:g} mm high" if self.round else f"{w:g} x {d:g} x {h:g} mm build volume"
        return f"{self.name}, {self.nozzle_mm:g} mm nozzle, {area}"

    def mismatches(self, job: Job) -> list[str]:
        """How the machine a job was sliced for differs from this one; empty when they are the same."""
        s = job.settings()
        if s["printer_model"] != self.name:
            return [f"sliced for {s['printer_model']}, not {self.name}"]
        found = []
        nozzles = {float(v) for v in re.split("[,;]", s["nozzle_diameter"] or "") if v}
        if nozzles != {self.nozzle_mm}:
            found.append(f"sliced for a {s['nozzle_diameter']} mm nozzle, not {self.nozzle_mm:g} mm")
        bed = [tuple(float(v) for v in p.split("x")) for p in (s["printable_area"] or "").split(",") if p]
        if len(bed) != len(self.bed) or any(math.dist(a, b) > 0.01 for a, b in zip(bed, self.bed)):
            found.append(f"sliced for another bed than that of {self.describe()}")
        return found

    def made_for(self, job: Job) -> bool:
        return not self.mismatches(job)


class State(str, Enum):
    IDLE = "idle"
    PRINTING = "printing"           # preparing and heating included
    PAUSED = "paused"
    FINISHED = "finished"
    FAILED = "failed"
    UNKNOWN = "unknown"             # anything a driver does not recognise; nothing is sent in this state


READY = frozenset({State.IDLE, State.FINISHED, State.FAILED})


@dataclass
class Status:
    state: State
    progress_pct: float | None = None
    remaining_min: float | None = None
    file: str | None = None
    error: str | None = None
    details: dict = field(default_factory=dict)     # the printer's own report, for people; nothing here depends on it
    material: str | None = None                     # the loaded filament's type and the installed nozzle, where the printer
    nozzle_mm: float | None = None                  # reports them; a job for another one is refused

    def to_dict(self) -> dict:
        return asdict(self) | {"state": self.state.value}


class Printer(ABC):
    """One printer. A subclass implements `from_config`, `status`, `upload`, `start` and `stop`.

    A driver for one model sets `machine`. A driver that serves many leaves it out, and the model comes from `machine`
    in printers.toml.

    Every method raises RuntimeError with a message for the person when the printer cannot be reached, and PrinterRefused
    when the printer itself says no.
    """

    machine: Machine
    options: tuple[str, ...] | None = None      # keys its table in printers.toml may have; others are refused when set
    starts_jobs = True      # False when a person starts the job at the printer, for instance from an SD card

    def __init__(self, name: str, machine: Machine | None = None):
        self.name = name
        if machine is not None:
            self.machine = machine

    def __setattr__(self, key: str, value) -> None:
        if key in ("send", "require_ready"):
            raise TypeError(f"Printer.{key} may not be replaced: it holds the approval and safety checks")
        super().__setattr__(key, value)

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        for guarded in ("send", "require_ready"):
            if getattr(cls, guarded) is not getattr(Printer, guarded):
                raise TypeError(f"{cls.__name__} may not replace Printer.{guarded}: it holds the approval and safety checks")

    @classmethod
    @abstractmethod
    def from_config(cls, name: str, config: dict, machine: Machine) -> "Printer":
        """Build it from the [printer.NAME] table in printers.toml, without connecting."""

    @abstractmethod
    def status(self) -> Status:
        """Read the state. Must not move or heat anything."""

    @abstractmethod
    def upload(self, job: Job, remote: str) -> None:
        """Put the job on the printer under the name `remote` without starting it."""

    @abstractmethod
    def start(self, remote: str, approval: Approval) -> None:
        """Start the uploaded job. Where the printer allows it, first compare the file it holds with `approval.md5`."""

    @abstractmethod
    def stop(self) -> None:
        """Stop the current print."""

    def snapshot(self, out: Path) -> None:
        """Save one picture from the printer's camera to `out`, a .jpg. Must not move or heat anything."""
        raise RuntimeError(f"no camera support for {self.name} yet; look at the printer yourself")

    def stored_name(self, remote: str) -> str:
        """What the file is called on the printer, for people looking for it there."""
        return remote

    def require_ready(self, job: Job) -> None:
        """Raises SendRefused unless the job is for this printer and the printer can take a job now."""
        wrong = self.machine.mismatches(job)
        if wrong:
            raise SendRefused(f"not a job for {self.name}: {'; '.join(wrong)}")
        now = self.status()
        if now.state not in READY:
            raise SendRefused(f"printer is {now.state.value}; a job is sent only when it is idle or its last job has ended")
        material = (job.settings()["filament_type"] or "").split(";")[0]
        kind = lambda name: re.split(r"[-+ ]", name.strip().upper())[0]         # PLA for PLA-CF, PLA+ and PLA Silk
        if now.material and kind(now.material) != kind(material):
            raise SendRefused(f"the job is for {material} and {self.name} reports {now.material} loaded; load {material}, or correct "
                              "the filament setting on the printer")
        if now.nozzle_mm and abs(now.nozzle_mm - self.machine.nozzle_mm) > 0.01:
            raise SendRefused(f"the job is for a {self.machine.nozzle_mm:g} mm nozzle and {self.name} reports {now.nozzle_mm:g} mm")

    def send(self, job: Job, store: JobStore) -> dict:
        """Upload and start an approved job: exactly the file that was approved, once, only when the printer is ready."""
        from fab_agent.gcode_check import check
        with store.lock(self.name), tempfile.TemporaryDirectory() as private:
            approval = store.approval(job)
            if approval is None or approval.printer != self.name:
                raise SendRefused(f"no approval recorded for {job.sha256[:12]} on {self.name}")
            if approval.used_at:
                raise SendRefused(f"this approval was used at {approval.used_at}; printing again needs a new one")
            copy = Path(private) / job.name             # everything below reads this copy, so a swapped file changes nothing
            copy.write_bytes(job.path.read_bytes())
            mine = Job.load(copy)
            if mine.sha256 != approval.sha256:
                raise SendRefused("job file changed after approval")
            self.require_ready(mine)
            ftype = (mine.settings()["filament_type"] or "").split(";")[0]
            material = next((k for k, m in self.machine.materials.items() if m.slicer_type == ftype), None)
            if material is None:
                raise SendRefused(f"{self.name} has no limits for {ftype}")
            report = check(mine, material, self.machine)
            if not report["passed"]:
                raise SendRefused(f"the job fails the checks for {self.name}: {'; '.join(report['failures'])}")
            if self.starts_jobs and (ago := store.seconds_since_sent(self.name)) < RESEND_S:
                raise SendRefused(f"a job was sent to {self.name} {ago:.0f} s ago; wait for the printer to report it")
            # one name per job, so no job can replace another's file mid-print; plain characters that every printer accepts
            remote = f"{mine.sha256[:12]}-{re.sub(r'[^A-Za-z0-9._-]+', '_', mine.name)}"
            try:
                self.upload(mine, remote)
            except RuntimeError as err:
                raise SendRefused(f"upload failed: {err}") from err
            store.use(approval)
            store.mark_sent(self.name)
            try:
                self.start(remote, approval)
            except PrinterRefused as err:
                store.withdraw(job)
                store.clear_sent(self.name)
                raise SendRefused(f"start refused: {err}") from err
            except RuntimeError as err:
                raise StartUnconfirmed(f"the start was not confirmed; it may have started, go and look at {self.name} ({err})") from err
            return {"sha256": mine.sha256, "md5": approval.md5, "remote": self.stored_name(remote), "printer": self.name,
                    "started": self.starts_jobs}
