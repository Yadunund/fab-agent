# Agents

fab-agent works with agents in two ways. Your own agent can do the design work, or fab-agent can start one for you.

## Point your agent at this repository

Open this repository in Claude Code, Codex or any other coding agent and say what you want: "design a hook for my desk",
"change the bracket so it clears the drawer". The agent follows [skills/design-part/SKILL.md](../skills/design-part/SKILL.md).
It works under the same rules and the same checks as `fab make`, and it starts no second agent.

The agent keeps a design in a folder, for example `out/designs/desk-hook/`:

| File | What it holds |
|---|---|
| `requirements.json` | what was understood: dimensions, fits, joining method, looked-up specs, print settings |
| `part.py` | the build123d script that builds the part |
| `checks.json` | each requirement with its target, its measured value and whether it passed |

Three commands do the work. All print JSON, except `rules`.

| Command | What it does |
|---|---|
| `pixi run fab rules [--printer NAME]` | prints the rules and the JSON schemas for that printer |
| `pixi run fab check FOLDER [--printer NAME]` | runs `part.py` and reports `accepted` and `problems`; writes `part.step` and `part.stl` into the folder |
| `pixi run fab prepare FOLDER [--printer NAME]` | refuses and lists every reason unless the design is complete and accepted; otherwise slices, checks the print file and adds the job |

`prepare` runs the script again and uses nothing else from the folder. It refuses a folder with open questions, no joining
method, no checks, a check that failed, or checks older than the script or the requirements. Print settings come from `requirements.json`, so `--material`, `--strength` and `--fineness` are refused.

The job then shows up in `pixi run fab serve`, with the same 3D view and the same list of what the design rests on.
"How it prints" draws every line of the print file, coloured by its kind: step through the layers, or play them.
Jobs with the same `part_name` are listed as one design with versions, so keep the name when you revise a part.
Starting a print still needs your word for that job; see the last point of [Sessions](#sessions).

### Improve a part you already have

Export it as STEP and tell your agent what to change. `pixi run fab import PART.step` makes the folder and reports what is in the
file. `part.py` then works on your exact part, and `fab check` refuses any difference outside the areas the agent named.

STL and 3MF files hold only triangles and cannot be used for this. Fusion, SolidWorks, Onshape and FreeCAD all export STEP.

## fab make: an agent started for you

For scripts and other programs, `fab make` and `fab answer` start a coding agent in the background to write the CAD.
fab-agent hands it a prompt and gets JSON back. It validates the answer, runs the CAD script itself, and returns the
measurements.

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

### Sessions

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
| `warnings` | thin walls, overhangs, long bridges, slender pieces, and a brim that has to be trimmed off |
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
