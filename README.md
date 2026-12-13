<h1 align="center">fab-agent</h1>

<p align="center"><b>Describe a part. Get it made.</b></p>

<p align="center">An agent for manufacturing requests. It makes parts by 3D printing today; CNC and other processes are next.</p>

<p align="center">
  <img src="assets/hero.gif" width="880" alt="A one-sentence request for a headphone hook becomes a 3D model, passes 16 of 16 checks, is sliced, and waits for approval to print">
</p>

<p align="center">
  <a href="#try-it">Try it</a> ·
  <a href="#made-from-a-short-request">Examples</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#bring-your-own-printer">Printers</a> ·
  <a href="#bring-your-own-agent">Agents</a> ·
  <a href="docs/reference.md">Reference</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-c4420f"></a>
</p>

Ask for a part in your own words. fab-agent works out the requirements, looks up the size of the things it must fit, designs
it in CAD, measures the result, prepares the job for your machine and, once you approve, starts it.
**Nothing is made until you approve it.**

| Process | Support |
|---|---|
| **3D printing** (PLA, PETG, TPU) | works today: [see which printers](#bring-your-own-printer) |
| CNC milling, turning, laser cutting, sheet metal | [planned](#roadmap) |

## Made from a short request

<table>
<tr>
<td width="50%" valign="top"><img src="assets/parts/pi_mount.png" alt="Orange plate on four standoffs holding a Raspberry Pi board on an aluminium rail"><br>"Mount a <b>Raspberry Pi 4</b> flat on 2020 aluminium extrusion: M2.5 screws for the Pi, two M5 bolts into the extrusion"</td>
<td width="50%" valign="top"><img src="assets/parts/bearing_block.png" alt="Orange block with a bearing seated in it and two bolt holes in its base"><br>"Pillow block for a <b>608 bearing</b>, shaft axis 25 mm above the base, bolted down with two M5 bolts"</td>
</tr>
<tr>
<td valign="top"><img src="assets/parts/phone_stand.png" alt="Orange phone stand with a cable slot in the front lip"><br>"One-piece <b>phone stand</b> for a desk, phone leans back 20 degrees, with a slot so the charging cable can pass through"</td>
<td valign="top"><img src="assets/parts/cable_comb.png" alt="Orange comb with five round cable slots open at the top and a screw hole at each end"><br>"<b>Cable comb</b> that keeps five 6 mm cables side by side, cables press in from the top, two M3 screws hold it to the desk edge"</td>
</tr>
</table>

Orange is the designed part; the dark Pi, rail and bearing are stand-ins drawn to size. These are renders: none of the
four has been printed yet. All but the bearing block needed one to three follow-up answers, such as "on top of the desk"
or "it must not tip when I tap the phone".

## Try it

You need [pixi](https://pixi.sh), `git`, `curl`, `xvfb-run`, CMake, a C compiler, about 6 GB of disk, and a
[coding agent](#bring-your-own-agent) you are signed in to. Each request uses that agent's plan or credit.
**No printer needed:** without one, "Approve and print" runs a simulated print.

```bash
git clone https://github.com/Yadunund/fab-agent && cd fab-agent
pixi run setup                # downloads the slicer, builds a simulated printer
pixi run fab make "Headphone hook that screws under a desk with two M4 wood screws, holds a 40 mm wide headband"
pixi run fab serve            # review it at http://127.0.0.1:8800
```

`make` takes a few minutes. It prints the paths of the STEP and STL files and a session id, or questions if it needs to
know more. Use the same command to answer a question or to change the design:

```bash
pixi run fab answer SESSION "Make the lip 5 mm taller and round the front corners"
```

Set up for Linux x86-64. To use another platform, add it to `platforms` in [`pixi.toml`](pixi.toml) and point
[`scripts/setup.sh`](scripts/setup.sh) at the OrcaSlicer build for it.

More options, such as photos and print strength, are in the [reference](docs/reference.md#commands).

## How it works

The steps are the same for any process. Designing for 3D printing, slicing and talking to printers are what exists so far.

```mermaid
flowchart LR
  A["Ask"] --> B["Look up<br>sizes"] --> C["Design<br>and measure"] --> D["Prepare the job<br>and check it"] --> E["You<br>approve"] --> F["Make"]
  B -- "questions" --> A
  C -- "fix" --> C
```

- **It looks things up.** Published dimensions are saved with their source, or marked "assumed" when none is found.
- **It asks when something blocks the design.** If requirements conflict, you get a question, not a part that quietly misses one.
- **It designs for real hardware.** It works from a table of [20 common fits](docs/reference.md#fits): screws, nuts, inserts, bearings, extrusion.
- **It designs for assembly.** Every screw has room for its tool, and it uses as few kinds of fasteners as it can.
- **It checks the model.** The part must be one closed solid that fits the machine, with features where they were meant to be.
  Thin walls and steep overhangs are flagged for you to look at.
- **You hold the button.** One approval starts one job: one exact file, once, on one machine.

<p align="center"><img src="assets/review.png" width="760" alt="Web page for the phone stand: an Approve and print button, the sliced part, print time, filament and temperatures"></p>
<p align="center"><i>The review page for the phone stand, shown as it will sit on the print bed. You can turn the part in 3D, and also approve in
the terminal or by telling your agent.</i></p>

## Bring your own printer

| Printer | How | Tried on |
|---|---|---|
| **Bambu Lab A1** | over your network | a real printer |
| **Klipper**: Voron, Sovol, Qidi, Creality K1 and more | over your network | a simulated printer |
| **Prusa** with PrusaLink, or anything behind **OctoPrint** | over your network | a simulated printer |
| **Most others**: Creality, Elegoo, Anycubic, FlashForge, Artillery and more | SD card or USB stick | print files made and checked for 172 of 199 models |

Parts are designed, sliced and checked for your printer's own bed, nozzle and limits.
[Set yours up](docs/add-a-printer.md), or ask your agent to: the [`onboard-printer`](skills/onboard-printer/SKILL.md) skill
walks it from finding your model to the first print, and writes a driver if there is none.

## Bring your own agent

**To do the design work.** Set `FAB_AGENT` to any command that reads a prompt and prints an answer:

```bash
export FAB_AGENT=claude                 # Claude Code
export FAB_AGENT=codex                  # Codex CLI
export FAB_AGENT="./my-agent.sh"        # anything else: prompt on stdin, answer on stdout
```

Runs so far used Claude models. Codex and others should work but are untried: [tell us how it goes](https://github.com/Yadunund/fab-agent/issues).

**To ask for parts.** `make` and `answer` print JSON, so another agent can request a part, test it, and send back what it
measured. See [docs/agent-guide.md](docs/agent-guide.md).

<p align="center"><img src="assets/parts/camera_mount.png" width="460" alt="Orange bracket screwed to the back of a dark box the size of the camera"></p>

> **Example: a camera mount.** It holds an Intel RealSense D455 under the top plate of a LeKiwi robot: three M3 screws into nuts
> held in the part, two M4 screws for the camera, and nothing above the plate. **Printed in PLA, tested and works.** The whole
> part is [one Python file](examples/lekiwi_d455_mount/), with its thicknesses chosen by a stiffness sweep.

## Roadmap

The goal: describe a product, and get something you can build on any machine, source and ship.

**Now: single parts you can trust**
- Hole sizes corrected for each filament
- Print progress and failure notices on the review page

**Next: more ways to make things**
- CNC milling, then turning, laser cutting, sheet metal and more
- Design rules and safety checks for each process, and help choosing the right one for a part
- More printers proven on real hardware, and other kinds of 3D printing

**Then: full assemblies**
- Several parts designed together, with fits and clearances checked between them
- Screws, nuts, inserts and bearings chosen as part of the design
- Assembly steps and a bill of materials

**Later: products you can ship**
- Search suppliers such as McMaster-Carr and Alibaba for the best parts to join it all together
- Compare price, stock, lead time and minimum order, and design around what you can buy
- Cost per unit at 1, 100 and 10,000, and the best process at each volume
- Files and documents a manufacturer can quote from

## Contributing

Issues and pull requests are welcome. The most useful things right now: a request that came out wrong, a photo of a
part you printed, or an agent you got working. `pixi run test` runs the tests.

Built with [build123d](https://github.com/gumyr/build123d), [augura](https://github.com/pzfreo/augura),
[OrcaSlicer](https://github.com/OrcaSlicer/OrcaSlicer) and [bambu-rs](https://github.com/sksat/bambu-rs).
Licensed under [Apache-2.0](LICENSE).
