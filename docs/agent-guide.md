# Agents

fab-agent meets agents in two places: one does the design work inside it, and any agent can be its user.

## The agent that does the design work

fab-agent hands an agent a prompt and gets JSON back. It validates the answer, runs the CAD script itself, and returns
the measurements.

| Agent | Setting | Tried end to end |
|---|---|---|
| Claude Code | `FAB_AGENT=claude` | yes |
| Codex CLI | `FAB_AGENT=codex` | not yet; follows its documented command line |
| Any other | `FAB_AGENT="your command"` | yes, with `claude -p` as the command |

With `FAB_AGENT` unset, the first of `claude` and `codex` that is installed is used.

**Your own command** must read the prompt on stdin, print its answer on stdout, and exit with 0. The JSON schema is part
of the prompt. Text around the JSON is ignored, and an invalid answer is sent back twice before the run fails. The
command needs no memory: each prompt carries the conversation so far.

`FAB_CLAUDE_MODEL` picks the model Claude Code uses.

**What it can do on your machine.** Claude Code is started without your settings or hooks, with web search
for the first step and no tools for the design step. Any other command runs with whatever permissions you configured for
it. The CAD script the agent writes runs on your machine as you, without a sandbox.

## An agent as the user

Anything that can run a command can ask for a part and revise it.

```bash
pixi run fab make "Mount a RealSense D455 under the robot's top plate, pitched 5 degrees down, ..."
pixi run fab answer SESSION "It hits the drawer when that opens; make it 6 mm shorter"
```

Both print one JSON object on stdout and progress on stderr. They exit with 0 for `questions` and `ready`, otherwise 1.

| Field | Meaning |
|---|---|
| `status` | `questions`, `ready`, `checks_failed` or `error` |
| `session` | pass it to `answer` |
| `questions` | what must be answered first |
| `requirements` | with questions: what was understood so far, with looked-up values and their sources |
| `step`, `stl` | the part as it is printed: resting on z = 0, in millimetres |
| `design_checks` | each requirement with its target and measured value, as reported by the designing agent |
| `warnings` | thin walls, overhangs and other things the printability analysis flagged |
| `model_runs` | CAD scripts run |
| `error` | what went wrong |
| `failures` | print-file checks that failed |
| `estimates` | print time (min) and filament (g) |
| `max_nozzle_c`, `max_bed_c` | highest temperatures in the print file |
| `sha256` | the sliced job, for `approve` |

- **Give it context:** what the part holds, where it bolts on, what it must clear, and the frame the numbers are in.
- **Send back measurements.** "It hits the drawer by 6 mm" works better than "it does not fit". The accepted design is
  revised, not redrawn. Files in a session are replaced, so copy a version you want to keep.
- **Mind the frame.** The part comes back as it is printed, which may be upside down in use. Ask for the transform if
  you need it.
- **Pass on the person's choices:** material, fasteners, how the part is joined, and the approval.
- **Never approve on your own.** When the person tells you to print a job you have shown them, pass on their words:
  `pixi run fab approve JOB --printer NAME --chat "their words"`. One approval covers one job, once. Ask whether the bed
  is clear first. The words are saved with the job. fab-agent cannot check that a person really said them.
