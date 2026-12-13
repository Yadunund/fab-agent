# Use your printer

Copy `printers.example.toml` to `printers.toml` and describe your printer there. There are three ways in, easiest first.

**Let an agent do it.** Ask your coding agent to "onboard my printer" and point it at
[`skills/onboard-printer`](../skills/onboard-printer/SKILL.md). It finds the profile, checks everything without touching the
printer, writes a driver if there is none, and asks you before the first print.

Two commands help either way:

```bash
pixi run fab machines ender-3 v3 se      # the exact name to use as `machine`
pixi run fab try-printer ender           # slices and checks test parts in every material; does not contact the printer
```

## 1. It has an SD card or USB stick

Works for almost any printer [OrcaSlicer](https://github.com/OrcaSlicer/OrcaSlicer) has a profile for. The job is designed,
sliced and checked for your printer; once you approve it, it is written to the card and you start it.

```toml
[printer.ender]
type = "sd_card"
folder = "/media/me/PRINTER"
machine = "Creality/Creality Ender-3 V3 SE 0.4 nozzle"      # Maker/profile name, as in OrcaSlicer
format = "gcode"                                            # or "gcode.3mf" for printers that want it, as Bambu Lab's do
```

```bash
pixi run fab make "..." --printer ender
pixi run fab approve JOB --printer ender
```

## 2. fab-agent can talk to it

| `type` | Printers | Tried on |
|---|---|---|
| `bambu_a1` | Bambu Lab A1 | a real printer |
| `klipper` | anything running Klipper with Moonraker: Voron, Sovol, Qidi, Creality K1 and many others | a simulated printer |
| `prusalink` | Prusa with PrusaLink: MK4S, MK4, MK3.9, XL, MINI, Core One | a simulated printer |
| `octoprint` | any printer controlled by OctoPrint | a simulated printer |

`printers.example.toml` shows what each one needs.

## 3. Write a driver

A driver is one Python file. Put it beside `printers.toml` and use `type = "my_printer:MyPrinter"`.

```python
from fab_agent.printers.base import Printer, PrinterRefused, State, Status

class MyPrinter(Printer):
    def __init__(self, name, machine, address):
        super().__init__(name, machine)
        self.address = address

    @classmethod
    def from_config(cls, name, config, machine):    # config is the [printer.NAME] table
        if not config.get("address"):
            raise RuntimeError(f"[printer.{name}] needs address")
        return cls(name, machine, config["address"])

    def status(self): ...                           # -> Status(State.IDLE, ...); State.UNKNOWN for anything unfamiliar
    def upload(self, job, remote): ...              # store the file without starting it
    def start(self, remote, approval): ...          # start that file
    def stop(self): ...
    def snapshot(self, out): ...                    # optional: save a camera picture as a .jpg
```

- `job.path` is a `.gcode.3mf`. `job.gcode()` is the plain G-code most printers want; `approval.md5` is its checksum.
  `remote` ends in `.gcode.3mf`; drop the `.3mf` when you send plain G-code.
- `Status(state, progress_pct, remaining_min, file, error, details)`: only `state` is required. `file` should contain the
  name you were given as `remote`, so a person can see which job is running.
- Map the printer's own states with care. Only `IDLE`, `FINISHED` and `FAILED` let a job be sent, and `FAILED` means the
  *last job* failed and the printer is ready for another. A printer that is itself in error, busy, starting up or asking
  for attention is `UNKNOWN`.
- Before starting, compare the file the printer holds with `approval.md5`, if it lets you read it back. If it does not,
  say so in the driver and set `verifies_file = False` in its test.
- Raise `RuntimeError` with a helpful message when the printer cannot be reached, and `PrinterRefused` when the printer itself
  answers no. The difference matters in `start`: after any other error the person is told that the print may have started.
- Set `starts_jobs = False` if a person has to start the print.
- You cannot replace `send`. It checks that this job was approved for this printer and not used yet, was sliced for this
  machine, passes its safety limits, and that the printer is ready. Only then does it call `upload` and `start`, with a
  private copy of the approved file.

Most printers speak HTTP: `fab_agent/printers/http.py` sends requests, tells a refusal from a lost answer, and keeps keys out of
error messages. Examples: [`octoprint.py`](../fab_agent/printers/octoprint.py), [`klipper.py`](../fab_agent/printers/klipper.py) and [`prusalink.py`](../fab_agent/printers/prusalink.py) (HTTP), [`sd_card.py`](../fab_agent/printers/sd_card.py),
[`bambu.py`](../fab_agent/printers/bambu.py) (another program does the talking).

**Test it without the hardware.** Every driver runs the same tests against a simulated printer, which you provide:

```python
import pytest
from fab_agent.printers import orca
from fab_agent.printers.contract import PrinterContract

class TestMyPrinter(PrinterContract):
    machine = orca.machine("Maker/profile name")
    verifies_file = True

    @pytest.fixture
    def printer(self):
        with my_simulated_printer() as address:
            yield MyPrinter("test", self.machine, address)
```

Keep the test beside `my_printer.py` and run it from the repository's root:

```bash
pixi run -e cad python -m pytest PATH/test_my_printer.py
```

On the real printer, start with `status`, then one small print while you stand next to it. To contribute a driver, put it
in `fab_agent/printers/` and add it to `TYPES` in `fab_agent/printers/__init__.py`.

## What the machine profile decides

Bed shape, origin, height, nozzle, materials and print settings come from OrcaSlicer's profile. Every job is checked against
them before you can approve it, and again before it is sent. A job for one machine is refused by any other, and by the same
model with another nozzle. Anything in the print file that moves or heats the printer in a way the check does not
understand is refused too. Two things can be set for a printer in `printers.toml`:

```toml
travel = {X = [-50, 270]}       # mm: how far its start and end sequences may move; the default is 12 mm beyond the bed
limits = {PLA = [250, 70]}      # highest nozzle and bed temperature in C; the defaults are 240/70, PETG 270/90, TPU 250/60
```

Some printers need more: a Bambu Lab P1S purges at 250 C, so its PLA jobs are refused until you allow that. Some need less: a
default can be above what your printer is rated for, so compare them. Take the values from the maker. They are safety limits.

Profiles for a maker that is not there yet:
`git -C external/orca-profiles sparse-checkout add resources/profiles/MAKER`.
