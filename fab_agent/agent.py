"""Ask a coding agent for one structured answer.

Any agent with a command line works: `FAB_AGENT` is a command that reads a prompt on stdin and prints its answer.

  FAB_AGENT="codex exec --skip-git-repo-check -"
  FAB_AGENT="opencode run"
  FAB_AGENT="./my-agent.sh"

The schema travels in the prompt, the answer is validated here, and an invalid one goes back to the agent.
`FAB_AGENT=codex` and `FAB_AGENT=claude` are short names; with FAB_AGENT unset, the first of them installed is used.
Claude Code is called with its own schema support and with no settings, hooks or
tools beyond those the call names. Other commands run with whatever tools and settings they are configured with.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from jsonschema import Draft202012Validator

CLAUDE_MODEL = os.environ.get("FAB_CLAUDE_MODEL", "claude-opus-5-5")
TRIES = 3
KNOWN = {"claude": ["claude"], "codex": ["codex", "exec", "--skip-git-repo-check", "-"]}


class AgentError(RuntimeError):
    pass


def ask(prompt: str, system: str, schema: dict, tools: tuple[str, ...] = (), read_dirs: tuple[Path, ...] = (),
        session: str | None = None, effort: str = "medium", timeout_s: int = 900) -> tuple[dict, str]:
    """Returns the answer, valid against `schema`, and the session id to pass back to continue the conversation."""
    command = agent_command()
    if command == ["claude"]:
        return _claude(prompt, system, schema, tools, read_dirs, session, effort, timeout_s)
    return _command(command, prompt, system, schema, tools, session, timeout_s)


def agent_command() -> list[str]:
    wanted = os.environ.get("FAB_AGENT", "").strip()
    if wanted:
        command = list(KNOWN.get(wanted) or shlex.split(wanted))
        if "/" in command[0]:                           # the agent runs in a folder of its own
            command[0] = str(Path(command[0]).expanduser().resolve())
        return command
    for name, command in KNOWN.items():
        if shutil.which(name):
            return command
    raise AgentError("no agent found: set FAB_AGENT to a command that reads a prompt on stdin and prints its answer")


def _workdir() -> Path:
    d = Path(tempfile.gettempdir()) / f"fab-agent-{os.getuid()}"
    d.mkdir(mode=0o700, exist_ok=True)
    return d


def _run(cmd: list[str], prompt: str, cwd: Path, timeout_s: int) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    try:
        return subprocess.run(cmd, input=prompt, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout_s)
    except FileNotFoundError:
        raise AgentError(f"`{cmd[0]}` is not installed; set FAB_AGENT to your agent's command") from None
    except subprocess.TimeoutExpired:
        raise AgentError(f"the agent did not answer within {timeout_s} s") from None


# ---- any command: prompt on stdin, answer on stdout ----

def last_json(text: str) -> dict | None:
    """The last complete JSON object in the text; prose and code fences around it are ignored."""
    found, i, decoder = None, text.find("{"), json.JSONDecoder()
    while i != -1:
        try:
            value, end = decoder.raw_decode(text, i)
            found, i = value, text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
    return found


def _command(command, prompt, system, schema, tools, session, timeout_s) -> tuple[dict, str]:
    """The command keeps no memory between calls, so the conversation is kept here and sent whole each time."""
    session = session or uuid.uuid4().hex
    log = _workdir() / f"{session}.json"
    turns = json.loads(log.read_text()) if log.exists() else []
    turns.append({"from": "user", "text": prompt})
    for _ in range(TRIES):
        head = [system, "Answer with one JSON object that validates against this JSON Schema, and nothing else:",
                json.dumps(schema)]
        if "WebSearch" in tools:
            head.append("Use your web search and page reading tools for the look-ups.")
        if not tools:
            head.append("Do not run commands or change files; only answer.")
        talk = "\n\n".join(f"[{t['from']}]\n{t['text']}" for t in turns)
        run = _run(command, "\n\n".join(head) + "\n\nThe conversation so far:\n\n" + talk, _workdir(), timeout_s)
        if run.returncode != 0:
            raise AgentError((run.stderr or run.stdout).strip()[-500:] or f"{command[0]} exited with {run.returncode}")
        answer = last_json(run.stdout)
        errors = ["no JSON object in the answer"] if answer is None else [
            f"{'/'.join(map(str, e.path)) or 'answer'}: {e.message[:200]}" for e in Draft202012Validator(schema).iter_errors(answer)]
        turns.append({"from": "you", "text": run.stdout.strip() if answer is None else json.dumps(answer)})
        if not errors:
            log.write_text(json.dumps(turns))
            return answer, session
        turns.append({"from": "user", "text": "That answer is not valid: " + "; ".join(errors[:5])})
    raise AgentError(f"no valid answer in {TRIES} tries: {'; '.join(errors[:5])}")


# ---- Claude Code ----

def _claude(prompt, system, schema, tools, read_dirs, session, effort, timeout_s) -> tuple[dict, str]:
    cmd = ["claude", "-p", "--safe-mode", "--restricted", "--strict-mcp-config", "--setting-sources", "",
           "--model", CLAUDE_MODEL, "--effort", effort, "--system-prompt", system, "--tools", ",".join(tools),
           "--output-format", "json", "--json-schema", json.dumps(schema)]
    if tools:
        cmd += ["--allowedTools", ",".join(tools)]
    for d in read_dirs:
        cmd += ["--add-dir", str(Path(d).resolve())]
    if session:
        cmd += ["--resume", session]
    run = _run(cmd, prompt, _workdir(), timeout_s)          # sessions resume from the folder they began in
    try:
        out = json.loads(run.stdout)
    except json.JSONDecodeError:
        raise AgentError((run.stderr or run.stdout).strip()[-500:] or f"claude exited with {run.returncode}") from None
    if out.get("is_error") or not isinstance(out.get("structured_output"), dict):
        raise AgentError(f"{out.get('subtype')}: {str(out.get('result'))[:500]}")
    return out["structured_output"], out["session_id"]
