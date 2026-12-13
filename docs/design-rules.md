# Design rules

Rules every part follows, whether a person or the model writes its build123d code. Each one exists because a
part went wrong without it.

## Declare the intent, check it on every build

A part declares what it is meant to be, and every build is checked against that before export or slicing
(`fab_agent/intent.py`):

```python
intent = {
    "mirror": ["XZ"],                                   # planes the part is symmetric across
    "material_at": {"rib +y": (98, 24, 69)},            # a point inside every feature that must exist
    "empty_at": {"insert hole y0": (100, 0, 81.1)},     # a point inside every hole, slot or pocket
    "tool_access": {"M4 driver": {"from": (0, 0, 5), "to": (0, 0, 80), "d": 8}},   # a straight, clear path per fastener
}
```

A build with no intent, or one that differs from it, is not exported, sliced or offered for approval. Validity,
solid count and printability checks cannot see a feature built in the wrong place; only the designer's intent
can.

*Why:* a part whose two ribs are both shifted 4 mm the same way is still valid, solid and printable. Only the declared
symmetry shows that it is wrong.

## Design for assembly

- **Easy to put together.** Parts locate themselves, go in from one direction where possible, and cannot be fitted the
  wrong way round. Nuts are held in place, so one hand and one tool are enough. Everything can be taken apart again.
- **Room for the tool.** Every screw, nut and insert has a straight, clear path for its head and its tool, declared in
  `tool_access` and checked on every build. Only the part itself is checked, so think about the parts around it too.
- **Few kinds of parts.** One screw size and length wherever possible, standard sizes, the same part for left and right,
  and one piece rather than several.

## Build centred features centred

Sketch on the feature's own centre plane and extrude with `both=True`, or place a centred solid
(`Box`, `Cylinder` at a `Location`). Never combine a plane offset with a one-sided extrude to centre a feature:
`Plane.XZ`'s normal is −Y, so `Plane.XZ.offset(d)` moves to y = −d while `extrude(amount=...)` grows toward −Y,
and the two errors do not cancel.

*Why:* combining the two puts both ribs off centre the same way (`tests/test_intent.py` has an example).

## Print and fit

- Size holes and slots for their fit case (`sim/fitcases/fitcases.json`) at the design value, not the nominal.
- In the print orientation: no unsupported overhang steeper than 45° from vertical, no unsupported bridge over
  10 mm, walls and ribs at least 1.2 mm, a 0.4 mm chamfer on first-layer edges.
- Stand the part on at least 15 mm² of bed for each mm of height. Below that the slicer adds a 5 mm brim.
- Keep free-standing posts and blades lower than 10 times their thickness. Over 20 times, the job is refused.

  *Why:* the nozzle pushes sideways on what it prints, and on many printers the bed moves too. Thin rings and posts come loose.
- Everything that should start on the bed must reach it: a feature ending 0.5 mm short prints in mid-air.
