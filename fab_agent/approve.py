"""Approve a checked job and start it: the one path behind the terminal, the web page and approval given in chat."""

from __future__ import annotations

import sys

from fab_agent.job import Job, JobStore
from fab_agent.printers.base import Printer


def approve_and_send(store: JobStore, job: Job, printer: Printer, approved_by: str, via: str) -> dict:
    """Records the approval only when the printer is ready, then sends exactly that job."""
    with store.lock(printer.name):
        printer.require_ready(job)
        store.approve(job, approved_by=approved_by, via=via, printer=printer.name)
        try:
            return printer.send(job, store)
        except BaseException:
            approval = store.approval(job)
            if approval and not approval.used_at:       # nothing was started: the person decides again
                store.withdraw(job)
            raise


def find(store: JobStore, prefix: str) -> Job:
    hits = [j for j in store.jobs() if len(prefix) >= 4 and j.sha256.startswith(prefix.lower())]
    if len(hits) != 1:
        raise KeyError(f"{len(hits)} jobs match {prefix!r}; give at least 4 characters that match one job")
    return hits[0]


def in_chat(store: JobStore, prefix: str, printer: Printer, words: str, approved_by: str = "person") -> dict:
    """Sends the job on the approval a person gave an agent in conversation; their own words are kept as the record."""
    if not words.strip():
        raise PermissionError("approval in chat needs the person's own words")
    job = find(store, prefix)
    report = store.report(job) or {"passed": False, "failures": ["not checked"]}
    if not report["passed"]:
        raise PermissionError("cannot be approved: " + "; ".join(report["failures"]))
    return approve_and_send(store, job, printer, approved_by, f"chat: {words.strip()}")


def in_terminal(store: JobStore, prefix: str, printer: Printer, approved_by: str = "person", ask=input,
                is_terminal=lambda: sys.stdin.isatty()) -> dict | None:
    """Shows the job and sends it once the person types the start of its hash; None when they do not."""
    if not is_terminal():
        raise PermissionError("approval needs a person at an interactive terminal")
    job = find(store, prefix)
    report = store.report(job) or {"passed": False, "failures": ["not checked"]}
    if not report["passed"]:
        raise PermissionError("cannot be approved: " + "; ".join(report["failures"]))
    s, e = job.settings(), job.estimates()
    print(f"{job.name}\n  file      {job.path}\n  sha256    {job.sha256}\n  material  {s.get('filament_settings_id')}\n"
          f"  plate     {s.get('curr_bed_type')}\n  estimate  {e['print_time_min']} min, {e['filament_g']} g\n"
          f"  checks    pass\n  printer   {printer.name} ({printer.machine.name})")
    code = job.sha256[:8]
    if ask(f"Type {code} to approve and print, anything else to cancel: ").strip().lower() != code:
        return None
    return approve_and_send(store, job, printer, approved_by, "terminal")
