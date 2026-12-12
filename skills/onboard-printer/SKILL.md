---
name: onboard-printer
description: Set up any 3D printer for fab-agent, whatever the brand. Use when a person wants to add, connect or configure a printer, asks whether their printer is supported, or when a printer's jobs are refused by the safety checks. Finds the slicer profile, picks the way to send jobs, sets limits from the maker's data, writes and tests a driver when none exists, and ends with a first print the person approves.
---

# Onboard a printer

Goal: the person's printer is in `printers.toml`, passes every check, and has made one small print they are happy with.
Work from the repository's root. [docs/add-a-printer.md](../../docs/add-a-printer.md) is the reference.

## Rules

- **Never start a print, heat or move a printer on your own.** Reading its status is fine once the person has asked you to
  connect it. A print needs their word for that job, with the bed clear and them beside the printer.
- **Never raise a limit to make a check pass.** A refused job means the check or the limit is wrong, or the job is dangerous.
  Find out which, with a source.
- **Look things up; do not guess or ask.** Sizes, temperatures and protocols come from the maker's documents. Ask the person
  only what they alone know: which printer and nozzle, how it is connected, its address.
- **Keep secrets out of sight.** `printers.toml` may already hold access codes. Do not open or print it: list its tables with
  `grep '^\[printer' printers.toml` and append yours. Write a placeholder for a password or key and let the person type it.
  Git ignores the file.
- **Brand details stay in the driver or in `printers.toml`**, never in shared code.

## 1. Find the machine

Ask for the exact model and nozzle size if you do not have them, then:

```bash
pixi run fab machines creality ender-3 v3 se 0.4      # prints names like "Creality/Creality Ender-3 V3 SE 0.4 nozzle"
```

Nothing found: try fewer words, then add the maker's profiles (docs, last section). If OrcaSlicer has no profile at all, stop
and tell the person; a machine cannot be made up from a similar one.

## 2. Choose how jobs get there

Take the first that fits. Check the maker's documents for what the model really offers.

| The printer | `type` |
|---|---|
| Bambu Lab A1, 0.4 mm nozzle | `bambu_a1` |
| runs Klipper with Moonraker (often port 7125) | `klipper` |
| Prusa with PrusaLink | `prusalink` |
| is controlled by OctoPrint | `octoprint` |
| reads an SD card or USB stick, and the person is fine with that | `sd_card` |
| has another network interface with a public description | write a driver, step 5 |

If a driver and a card are both possible, tell the person in one line each and let them choose; a card can be set up now and
replaced by a driver later. Check in the maker's documents what the printer prints from a card: `sd_card` writes plain
`.gcode`, or the packed `.gcode.3mf` with `format = "gcode.3mf"`, which Bambu Lab printers want.

## 3. Write its entry

Append a `[printer.NAME]` table to `printers.toml`, copied from `printers.example.toml`.

No driver yet? Use `type = "sd_card"` with any folder for step 4. Change it in step 5 to `type = "my_driver:MyClass"`, the
file's name and the class in it, and run `try-printer` again.

## 4. Try it without touching the printer

```bash
pixi run fab try-printer NAME
```

It slices test parts in every material and quality, checks each print file, and says where the origin is, how far the
machine may travel and how hot it may get.

**Compare with the maker's specification even when everything passes**: bed size, height, origin, and `limits_c`. The default
temperatures fit most printers, not all. Where one is above what the maker allows, set `limits` down to the maker's value.

When something is refused, read the reason:

| Reason | What to do |
|---|---|
| moves outside the travel range | Find the machine's real travel in its documents or firmware configuration. If its own start or end sequence needs it, set `travel` for this printer |
| a temperature above the limit | See what it is for. A short purge by the maker's own sequence, within the nozzle's rating: set `limits`. Otherwise leave it refused |
| a command neither the slicer nor the maker's profile uses | Do not work around it. The profile may be broken or changed; show the person the line |
| the slicer refused | A fault in the profile. Look for a newer one, or a report in OrcaSlicer's issues |

`limits` takes nozzle and bed together, like `limits = {PLA = [250, 70]}`: change only the number that was refused, only as far
as needed, and copy the other from `limits_c`.

Before you raise `travel` or `limits`, tell the person the value, why it is needed and where it comes from, and get their yes.
Add the source as a comment beside it. Run `try-printer` again until it passes for the materials they use. A printer whose
only failures are in materials they do not use is fine; say so.

## 5. Write a driver, only if step 2 ended there

1. Read the printer's interface description: signing in, upload, start, stop, every state it can report, and whether a stored
   file can be read back or has a checksum.
2. Follow section 3 of the guide. Put the file beside `printers.toml` with a name no Python package has, such as
   `acme_driver.py`. `octoprint.py` and `klipper.py` are good models, and `http.py` handles HTTP, sign-in and errors.
3. Map states with care: anything that is not clearly "idle" or "the last job ended" is `State.UNKNOWN`.
4. Write a simulated printer that enforces the real rules, sign-in and busy states included, and a test class from
   `PrinterContract`. Run it from the repository's root: `pixi run -e cad python -m pytest PATH/test_acme.py`. Add tests for a
   wrong password, a printer that is busy or in error, and a lost answer to `start`: a dropped connection, and a 502 or 504
   from a proxy. Those must give `StartUnconfirmed`, and the simulated printer must have counted one print.
5. If the interface adds commands of its own around a print, as OctoPrint's scripts do, tell the person: they are not part of
   the checked file.
6. Say plainly that the driver has only met a simulation so far.

## 6. Say hello to the real printer

With the person's go-ahead, read its status. This moves nothing.

```bash
pixi run fab status --printer NAME
```

Check with them that the state, and the file name if it shows one, match what the printer's own screen says. For `sd_card`,
check that the folder is the card and not a folder on the computer.

## 7. First print

1. Pick something small, flat and short, in a material they have, for instance:
   `pixi run fab make "Flat plate 40 x 20 x 3 mm with two 5 mm holes 20 mm apart, PLA" --printer NAME`
2. Show them the job: time, filament, `max_nozzle_c`, `max_bed_c` and the checks, all in the answer.
3. Ask them to load the filament, clear the bed, stay beside the printer, and say go.
4. Send it on their word: `pixi run fab approve JOB --printer NAME --chat "their words"`. With `sd_card` they start it
   themselves.
5. Follow `status` to the end and tell them how it goes. With `sd_card` it only shows that the card is there, so ask them. If the answer says it may have started, ask them to look first; do
   not send again.
6. Ask how it came out: did it stick, is the size right, anything odd on the bed or in the start sequence?

## 8. Finish

Tell the person in a few lines: how jobs get to the printer, which materials pass, what limits you changed and why, what is
still untested. If you wrote a driver that worked on real hardware, offer to contribute it: move it to
`fab_agent/printers/`, add it to `TYPES`, its test to `tests/`, and a row to the table in the guide, then run
`pixi run test`.
