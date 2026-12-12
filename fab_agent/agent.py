"""Ask another Claude agent for one structured answer, through the Claude Code command line.

It uses the sign-in Claude Code already has. The agent starts clean: none of the person's settings, hooks,
skills or MCP servers, and only the tools named in the call, so it cannot run commands or write files.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

MODEL = "claude-opus-5-5"


class AgentError(RuntimeError):
    pass


def ask(prompt: str, system: str, schema: dict, tools: tuple[str, ...] = (), read_dirs: tuple[Path, ...] = (),
        session: str | None = None, effort: str = "medium", timeout_s: int = 900) -> tuple[dict, str]:
    """Returns the answer, valid against `schema`, and the session id to pass back to continue the conversation."""
    cmd = ["claude", "-p", "--safe-mode", "--restricted", "--strict-mcp-config", "--setting-sources", "",
           "--model", MODEL, "--effort", effort, "--system-prompt", system, "--tools", ",".join(tools),
           "--output-format", "json", "--json-schema", json.dumps(schema)]
    if tools:
        cmd += ["--allowedTools", ",".join(tools)]
    for d in read_dirs:
        cmd += ["--add-dir", str(Path(d).resolve())]
    if session:
        cmd += ["--resume", session]
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    cwd = Path(tempfile.gettempdir()) / f"fab-agent-{os.getuid()}"      # sessions resume from the folder they began in
    cwd.mkdir(mode=0o700, exist_ok=True)
    try:
        run = subprocess.run(cmd, input=prompt, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout_s)
    except FileNotFoundError:
        raise AgentError("the `claude` command is not installed") from None
    except subprocess.TimeoutExpired:
        raise AgentError(f"the agent did not answer within {timeout_s} s") from None
    try:
        out = json.loads(run.stdout)
    except json.JSONDecodeError:
        raise AgentError((run.stderr or run.stdout).strip()[-500:] or f"claude exited with {run.returncode}") from None
    if out.get("is_error") or not isinstance(out.get("structured_output"), dict):
        raise AgentError(f"{out.get('subtype')}: {str(out.get('result'))[:500]}")
    return out["structured_output"], out["session_id"]
