"""Printers by name: `mock` for the simulated one, or a [printer.NAME] table in printers.toml.

`type` in that table says which driver to use: a name in `TYPES`, or `module:Class` for one kept outside fab-agent.
`machine` names the printer's OrcaSlicer profile, for drivers that serve more than one model.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import tomllib
from pathlib import Path

from fab_agent.printers import orca
from fab_agent.printers.bambu import BambuA1, isolated_simulated_a1, simulated_a1
from fab_agent.printers.base import READY, Machine, Material, Printer, PrinterRefused, SendRefused, State, Status
from fab_agent.printers.klipper import Klipper
from fab_agent.printers.octoprint import OctoPrint
from fab_agent.printers.prusalink import PrusaLink
from fab_agent.printers.sd_card import SdCard

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(os.environ.get("FAB_PRINTERS", ROOT / "printers.toml"))      # kept out of git: it holds access codes
TYPES: dict[str, type[Printer]] = {"bambu_a1": BambuA1, "klipper": Klipper, "octoprint": OctoPrint, "prusalink": PrusaLink,
                                   "sd_card": SdCard}
MOCK = "mock"


def _entry(name: str, config: Path) -> dict:
    if not config.exists():
        raise RuntimeError("no printers.toml: copy printers.example.toml to printers.toml and fill it in")
    entry = tomllib.loads(config.read_text()).get("printer", {}).get(name)
    if entry is None:
        raise RuntimeError(f"printers.toml has no [printer.{name}]")
    return entry


def driver(name: str, config: Path | None = None) -> type[Printer]:
    """The driver class of a named printer."""
    if name == MOCK:
        return BambuA1
    kind = _entry(name, config or CONFIG).get("type")
    if kind in TYPES:
        return TYPES[kind]
    if not kind or ":" not in kind:
        raise RuntimeError(f"[printer.{name}] needs `type`: one of {', '.join(TYPES)}, or module:Class")
    module, _, attr = kind.partition(":")
    folder = str((config or CONFIG).resolve().parent)
    if folder not in sys.path:
        sys.path.append(folder)                         # a driver file may sit beside printers.toml
    try:
        cls = getattr(importlib.import_module(module), attr)
    except (ImportError, AttributeError) as err:
        raise RuntimeError(f"[printer.{name}]: cannot load {kind}: {err}") from err
    if not (isinstance(cls, type) and issubclass(cls, Printer)):
        raise RuntimeError(f"[printer.{name}]: {kind} is not a Printer")
    return cls


def machine(name: str, config: Path | None = None) -> Machine:
    """The hardware behind a named printer, without connecting to it."""
    cls = driver(name, config)
    entry = {} if name == MOCK else _entry(name, config or CONFIG)
    own = getattr(cls, "machine", None)
    try:
        if cls.options is not None:
            unknown = set(entry) - {"type", "machine", "travel", "limits", *cls.options}
            if unknown:
                raise RuntimeError(f"does not know {', '.join(sorted(unknown))}")
        if own and "machine" in entry:
            raise RuntimeError(f"is always a {own.name} with a {own.nozzle_mm:g} mm nozzle; remove `machine`")
        if own:
            return orca.adjusted(own, entry.get("travel"), entry.get("limits"))
        if "machine" not in entry:
            raise RuntimeError("needs `machine`: \"Maker/profile name\" as in OrcaSlicer")
        return orca.machine(entry["machine"], entry.get("travel"), entry.get("limits"))
    except RuntimeError as err:
        raise RuntimeError(f"[printer.{name}] in printers.toml: {err}") from None


@contextlib.contextmanager
def connect(name: str, config: Path | None = None):
    """The named printer. `mock` starts the simulated one for as long as the block runs."""
    if name == MOCK:
        with simulated_a1() as printer:
            yield printer
    else:
        yield driver(name, config).from_config(name, _entry(name, config or CONFIG), machine(name, config))


@contextlib.contextmanager
def isolated(name: str = MOCK, print_s: float = 120.0, tick_s: float = 1.0):
    """A simulated printer that only this process uses, on free ports. Yields the connected driver and the folder holding
    every file the printer received; both are gone when the block ends."""
    if name != MOCK:
        raise ValueError("only the mock printer can be simulated")
    with isolated_simulated_a1(print_s=print_s, tick_s=tick_s) as (printer, sim):
        yield printer, sim.files
