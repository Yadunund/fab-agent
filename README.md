<h1 align="center">fab-agent</h1>

<p align="center"><b>Describe a part in a sentence. Approve it on your phone. Print it.</b></p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-c4420f"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-22252a">
  <img alt="Printer: Bambu Lab A1" src="https://img.shields.io/badge/printer-Bambu%20Lab%20A1-22252a">
  <img alt="CAD: build123d" src="https://img.shields.io/badge/CAD-build123d-22252a">
  <img alt="Slicer: OrcaSlicer 2.5.3" src="https://img.shields.io/badge/slicer-OrcaSlicer%202.5.3-22252a">
  <img alt="Environment: pixi" src="https://img.shields.io/badge/env-pixi-22252a">
</p>

<p align="center">
  <img src="assets/hero.png" width="880" alt="A part modelled and sliced for the A1, reviewed on the phone page with an Approve and print button, then approved and printing">
</p>

- 🗣️ **Plain-language requests.** Claude Opus 5.5 turns the request into checkable requirements, asks only what blocks it (a missing dimension, the joining method), then writes the part in [build123d](https://github.com/gumyr/build123d).
- 🧪 **Every model is executed and checked.** One valid solid, [augura](https://github.com/pzfreo/augura) printability (overhangs, walls, bed fit), and holes sized for 20 real mating parts: screws, heat-set inserts, bearings, V-slot, Raspberry Pi.
- 🔒 **Nothing prints without you.** You approve the exact file on your phone; the A1 starts it only if the file on the printer has the approved md5, and only when the printer is idle.

## Try it

Linux x86-64 with [pixi](https://pixi.sh), `xvfb-run` and a C compiler.

```bash
git clone https://github.com/Yadunund/fab-agent && cd fab-agent
pixi run setup          # OrcaSlicer 2.5.3 + A1 profiles, printer client, mock A1
pixi run test
ant auth login          # or: export ANTHROPIC_API_KEY=...
pixi run -e cad python -m fab_agent make "bracket for 2020 extrusion, two M5 holes 20 mm apart, 4 mm thick"
pixi run -e cad python -m fab_agent serve --printer mock      # open http://127.0.0.1:8800
```

If the request leaves something open, `make` prints the questions and a session id; reply with
`python -m fab_agent answer <session> "..."`.

## Gallery

<table>
<tr>
<td align="center"><img src="assets/part-render.png" width="360" alt="Slicer render of the hole-plate test part"><br>Slicer render of a test part (holes 3–10 mm)</td>
<td align="center"><img src="assets/phone-review.png" width="240" alt="Phone page with checks passed and an Approve and print button"><br>Review: render, checks, time, filament, temperatures</td>
</tr>
<tr>
<td align="center"><img src="assets/phone-approved.png" width="240" alt="Phone page showing the approval time and route"><br>Approved: recorded per file hash, then sent</td>
<td align="center"><img src="assets/phone-jobs.png" width="240" alt="Job list with check status per job"><br>Job list</td>
</tr>
</table>

## What the slicer does to a hole

<p align="center"><img src="assets/hole-prediction.png" width="640" alt="Predicted minus designed hole diameter for 3 to 10 mm holes: within 0.002 mm at zero compensation, +0.2 mm with 0.1 mm compensation"></p>

Fitting circles to the A1's wall toolpaths reproduces designed holes within 0.002 mm, and +0.1 mm of hole
compensation moves them +0.2 mm. Remaining real-world undersize comes from the material, set per filament
from a printed tolerance coupon.

## How it works

```mermaid
flowchart LR
  R["request<br>+ photos"] --> I["intake<br>requirements or questions"]
  I -- questions --> P(("you"))
  P -- answers --> I
  I --> M["model<br>build123d via tool loop"]
  M -- "run: solid, augura, measurements" --> M
  M --> S["slice<br>OrcaSlicer CLI, A1 profile"]
  S --> G["G-code checks<br>temps, volume, travel, md5"]
  G --> U["phone page<br>Approve and print"]
  U --> A["A1 over LAN<br>FTPS upload, md5-guarded start"]
```

The part keeps the orientation it was modelled in: the slicer wrapper places it at the bed centre and turns
OrcaSlicer's auto-arrange and auto-orient off. Each request lives in a session under `out/sessions/`.

## Safety checks before approval

| Check | Rule |
|---|---|
| Printer and material | G-code header names the Bambu Lab A1 and the material asked for |
| Temperatures | every nozzle and bed setpoint within the material's limits (below) |
| Build volume | every extrusion of the part, arcs included, inside 256 × 256 × 256 mm |
| Travel | every move inside the A1's travel envelope, start and end sequences included |
| File identity | embedded plate md5 matches the G-code; the approval is bound to the file's sha256 |
| Printer state | a job is sent only when the printer is idle or finished |

| Material | Filament profile | Nozzle max (°C) | Bed max (°C) |
|---|---|---:|---:|
| PLA | Bambu PLA Basic @BBL A1 | 230 | 65 |
| PETG | Bambu PETG HF @BBL A1 | 270 | 80 |
| TPU | Bambu TPU 95A HF @BBL A1 | 250 | 45 |

Fineness: draft 0.28 mm, standard 0.20 mm, fine 0.12 mm. Strength: light (2 walls, 10 % infill),
standard (profile), strong (4 walls, 40 % infill). Build plate: Textured PEI.

<details>
<summary><b>The 20 fit cases</b> (dimensions from ISO 273, ISO 4032, ISO 4762, bearing and insert tables, the Raspberry Pi 4 drawing)</summary>

| Fit case | Mates with | Printed feature | Accepted (mm) |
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

</details>

## Printing on a real A1

1. On the printer: LAN Only Mode with **Developer Mode** on (third-party print starts need it from firmware 01.05.00.00).
2. `cp printers.example.toml printers.toml`, fill in the IP and serial, `export FAB_A1_ACCESS_CODE=...`.
3. `pixi run -e cad python -m fab_agent serve --printer a1 --host 0.0.0.0` and open the page on your phone.

The printer client is [bambu-rs](https://github.com/sksat/bambu-rs); tests run against the
[fakebambu](https://github.com/jc21/fakebambu) mock. The client carries a small patch in [`sim/patches/`](sim/patches/).

## Roadmap

- [ ] Per-material hole and contour compensation from printed tolerance coupons
- [ ] Caliper fit checklist on the phone page, feeding the calibration
- [ ] Photo inputs measured against a scale reference in the frame
- [ ] Print monitoring notices on the phone (done, failed, paused)
- [ ] 3D model and toolpath view on the phone page

## License

Apache-2.0. See [LICENSE](LICENSE). OrcaSlicer (AGPL-3.0) is run as a separate program, not linked.
