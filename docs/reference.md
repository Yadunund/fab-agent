# Reference

## Commands

| Command | What it does |
|---|---|
| `pixi run fab make "REQUEST" [--photo FILE ...] [--printer NAME]` | designs a part. Say the material (PLA, PETG, TPU), strength (light, standard, strong) or fineness (draft, standard, fine) in the request if they matter |
| `pixi run fab answer SESSION "TEXT"` | answers a question or changes the design |
| `pixi run fab serve [--printer NAME] [--port 8800] [--view-only]` | opens the review page. `--view-only` shows jobs in 3D and what the design rests on, never contacts a printer and cannot approve |
| `pixi run fab approve JOB [--printer NAME]` | reviews and approves a job in the terminal. `--chat "WORDS"` is for an agent passing on your approval |
| `pixi run fab rules [--printer NAME]` | prints the rules, fits, allowed settings and JSON schemas for designing a part yourself or with your own agent |
| `pixi run fab import FILE.step [--name NAME] [--solid N] [--printer NAME]` | starts a design from a part you already have: makes its folder and reports size, holes, flat faces, symmetry and print problems. Reads `.step`, `.stp` and `.brep`; `--solid` picks one of several parts in a file |
| `pixi run fab check FOLDER [--printer NAME]` | runs the folder's `part.py` and prints `accepted` and `problems` as JSON; writes `part.step` and `part.stl` into the folder |
| `pixi run fab prepare PART.stl [--material PLA] [--printer NAME]` | slices and checks a model you already have |
| `pixi run fab prepare FOLDER [--printer NAME]` | the same for a design folder (`requirements.json`, `part.py`, `checks.json`): runs the script again, refuses with every reason unless the design is complete and every check passed, and otherwise adds the job. Print settings come from `requirements.json` |
| `pixi run fab machines WORDS` | finds a printer model's name for `printers.toml` |
| `pixi run fab try-printer NAME` | slices and checks test parts for a printer, without contacting it |
| `pixi run fab status [--printer NAME]` | reads the printer's state |
| `pixi run fab look [--printer NAME]` | saves a picture from the printer's camera and prints its path (Bambu Lab so far) |
| `pixi run fab stop [--printer NAME]` | stops the running print |

`NAME` is a printer in `printers.toml`. Without it, a simulated Bambu Lab A1 is used. A part is designed, sliced and checked
for one machine and is refused by any other; see [Use your printer](add-a-printer.md). Each request is kept in `out/sessions/SESSION/`: the CAD script is
`part.py`, and `requirements.json` lists every looked-up value with its source.

## Checks before a job can be approved

| Check | Rule |
|---|---|
| Your own part | a design started with `fab import` is compared with the original; a difference of more than 0.02 mm outside the areas it says it changes is refused, and so is an area that reaches over 3 mm past its change |
| Printer and material | G-code header names the machine and the material asked for |
| Temperatures | nozzle and bed setpoints are present, and all within the material's limits (below) |
| Build volume | every extrusion of the part, arcs included, inside the machine's build volume (A1: 256 × 256 × 256 mm) |
| Travel | every move inside the machine's travel range, start and end sequences included |
| Grip on the bed | a part with under 15 mm² on the bed for each mm of height, or with a small separate foot, gets a 5 mm brim; a missing brim is refused. Every other part is printed without one |
| Everything is printed | every outline of the part has a printed line beside it, up to its full height, so nothing too thin vanishes |
| Bridges | lines printed over air: warning over 12 mm, refused over 30 mm |
| Slender pieces | free-standing posts and blades: warning when taller than 10 times their thickness, refused over 20. Long walls are only warned about |
| Steep overhangs | found on the CAD model, not on the print file: `fab check` lists them as warnings. A plain STL is not looked at |
| File identity | embedded plate md5 matches the G-code; an approval is for one file, one printer and one print |
| Commands | anything that moves or heats the printer in a way the check does not understand is refused |
| Printer state | a job is sent only when the printer is idle, or its last job finished or failed |
| Filament and nozzle | must match the job, on printers that report them (Bambu Lab so far) |

## Materials and print settings on the A1

| Material | Filament profile | Nozzle max (°C) | Bed max (°C) |
|---|---|---:|---:|
| PLA | Bambu PLA Basic @BBL A1 | 230 | 65 |
| PETG | Bambu PETG HF @BBL A1 | 270 | 80 |
| TPU | Bambu TPU 95A HF @BBL A1 | 250 | 45 |

Fineness: draft 0.28 mm, standard 0.20 mm, fine 0.12 mm. Strength: light (2 walls, 10 % infill),
standard (profile), strong (4 walls, 40 % infill). Build plate: Textured PEI.

The part keeps the orientation it was modelled in: auto-arrange and auto-orient are off.

## Fits

The designing agent is told to size holes, nut pockets and seats from this table. Dimensions come from ISO 273, ISO 4032, ISO 4762,
bearing and insert tables, and the Raspberry Pi 4 drawing.

| Fit | Mates with | Printed feature | Accepted (mm) |
|---|---|---|---:|
| `clearance_m2` | M2 screw shank | vertical through-hole | 2.1 – 2.6 |
| `clearance_m2_5` | M2.5 screw shank | vertical through-hole | 2.6 – 3.1 |
| `clearance_m3` | M3 screw shank | vertical through-hole | 3.1 – 3.6 |
| `clearance_m4` | M4 screw shank | vertical through-hole | 4.1 – 4.8 |
| `clearance_m5` | M5 screw shank | vertical through-hole | 5.1 – 5.8 |
| `clearance_m6` | M6 screw shank | vertical through-hole | 6.1 – 7.0 |
| `clearance_m8` | M8 screw shank | vertical through-hole | 8.1 – 10.0 |
| `clearance_m5_horizontal` | M5 screw shank | horizontal through-hole | 5.1 – 5.8 |
| `insert_m3` | heat-set insert M3-0.5-Standard (McMaster-Carr) | blind hole for heat-set insert | 3.8 – 4.2 |
| `insert_m4` | heat-set insert M4-0.7-Standard (McMaster-Carr) | blind hole for heat-set insert | 5.4 – 5.8 |
| `insert_m5` | heat-set insert M5-0.8-Standard (McMaster-Carr) | blind hole for heat-set insert | 6.2 – 6.6 |
| `bearing_608_housing` | 608 deep groove ball bearing | bearing seat bore | 22.0 – 22.15 |
| `bearing_608_shaft` | 608 deep groove ball bearing | printed shaft through bore | 7.8 – 7.95 |
| `bearing_625_housing` | 625 deep groove ball bearing | bearing seat bore | 16.0 – 16.15 |
| `bearing_625_shaft` | 625 deep groove ball bearing | printed shaft through bore | 4.8 – 4.95 |
| `nut_trap_m3` | ISO 4032 hex nut M3-0.5 | hex nut trap (across flats) | 5.6 – 5.9 |
| `nut_trap_m5` | ISO 4032 hex nut M5-0.8 | hex nut trap (across flats) | 8.1 – 8.4 |
| `counterbore_m3_shcs` | ISO 4762 M3 socket head cap screw | counterbore diameter | 5.88 – 6.48 |
| `vslot_2020_tab` | OpenBuilds V-slot 20x20 | locating tab width through slot neck | 5.85 – 6.15 |
| `rpi4_mount_pattern` | Raspberry Pi 4 Model B | M2.5 mounting hole pattern spacing X | 57.85 – 58.15 |

## What the slicer does to a hole

<p align="center"><img src="../assets/hole-prediction.png" width="640" alt="Predicted minus designed hole diameter for 3 to 10 mm holes: within 0.002 mm at zero compensation, +0.2 mm with 0.1 mm compensation"></p>

Nothing, unless you ask it to: the paths the nozzle follows match the designed hole size within 0.002 mm. Real holes still
come out a little small because plastic shrinks and spreads. That has to be measured on a printed test piece for each
filament, then corrected with the slicer's hole compensation setting, where +0.1 mm makes a hole 0.2 mm wider.

## Printing on a real A1

1. On the printer, turn on LAN Only Mode and then **Developer Mode**. Firmware 01.05.00.00 and later needs it for
   prints started by other software. It disconnects the printer from Bambu Cloud and the Handy app.
2. `cp printers.example.toml printers.toml`, keep the `a1` part and fill it in. Git ignores the file.
3. `pixi run fab status --printer a1` reads the printer's state without moving it.
4. `pixi run fab serve --printer a1`, or approve in the terminal with `pixi run fab approve JOB --printer a1`.

`serve` listens on this computer only. `--host 0.0.0.0` opens the page to your network, where **anyone who can reach it
can approve a print**; use it only on a network you trust.

The printer client is [bambu-rs](https://github.com/sksat/bambu-rs), with a small patch in [`sim/patches/`](../sim/patches/).
Tests run against a [simulated A1](../fab_agent/printers/simulated_a1.py).
