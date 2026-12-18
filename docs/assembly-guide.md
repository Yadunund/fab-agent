# Mechanical assemblies

fab-agent also designs multi-part mechanical assemblies from a written brief: every part a named solid, standard parts
(bearings, fasteners, seals, keys, gears) at catalogue dimensions, delivered as one STEP assembly. It is done when the
assembly moves as intended, carries the stated loads, can be put together by straight-line motions with room for tools, and
follows the machine-design rules below.

The coding agent does the design work and writes build123d. fab-agent gives it rules, parts, queries and checks; the agent
iterates until the checks are clean.

## Commands

| Command | What it does |
|---|---|
| `pixi run fab assembly rules` | prints this guide and the schema of `brief.json` |
| `pixi run fab assembly check DIR [--catalog FILE] [--catalog-map FILE]` | runs `DIR/assembly.py`, writes `DIR/assembly.step` and `DIR/checks.json`, prints the results; exits 0 only when no check failed |
| `pixi run fab assembly query DIR QUERY ...` | geometry queries, below; they measure and do not judge |

`DIR` holds `brief.json` (written by the agent) and `assembly.py`, which defines `build()` returning the bodies: build123d
solids whose `label` is the body's name. Importable helpers are in `fab_agent.assembly`.

### The catalogue

Standard-part dimensions come from an SQLite file given with `--catalog FILE` or the environment variable `FAB_CATALOG`.
No catalogue ships with fab-agent. Without one, designated parts are not checked against dimensions (the check reports
`skip`). The file holds a table or view `fab_parts` with a `designation` column, a `family` column and one column per
dimension in millimetres; the families and dimension names are listed at the top of `fab_agent/assembly/catalogue.py`.
A catalogue with other table and column names is read through a JSON mapping file (`--catalog-map FILE`,
`FAB_CATALOG_MAP`, or `<catalogue file>.map.json` beside it) that names the table, the designation column, the family and
which column holds which dimension, with an optional `scale` to millimetres. Dimension names are those of the family
(`outer`, `width`, `length`, ...); a mapping that names an unknown dimension or a missing column is an error, and
`fab assembly check` reports it and exits 1.

### Naming

Every body is named `<pos> <Name> [<designation>]`:

- `1 Input shaft`, `2 Housing`
- `7.1 Deep groove ball bearing [6204]`, `7.2 Deep groove ball bearing [6204]`: several of one position carry an instance index
- `5.3 Socket head screw [ISO 4762 M6x20]`
- `4 Helical pinion [z = 23, m_n = 2, beta = 15]`: gear data in the name; the keys are `z`, `m_n`, `beta` (or `β`) and `x`. Any
  other key, `b` for example, is a name error: it is never read as the helix angle
- `9 Lead screw [Tr 20x4]`: thread data in the name

The position is a number; the name starts with a letter. Standard parts carry the designation the catalogue knows.

Bracketed text is always the designation. Without brackets, the text after the name is a designation only when all of it
is a standard prefix (`ISO 4017 M8x30`, `DIN ...`), a thread (`M6`, `M6x20`, `Tr 20x4`) or gear data. A bare bearing
number (`6204`, `6204-2RS`) or size of three numbers (`20x35x7`) is a designation only when the catalogue has it or the
brief's parts list gives it as the `designation` of that position; otherwise it stays part of the name. `Spacer 30x10`,
`Plate 2024 alloy` and `Cover M6 pattern` are names. A designation is looked up in the catalogue only for a part the
brief lists with a `designation`, or whose family is a catalogue family; `3 Cover [rev A]` is just a note.

A body of a catalogue family (bearing, seal, screw, nut, washer, key, retaining ring, O-ring, dowel) must have a
designation, in its name or in the brief; the `designations` check fails otherwise. A part made to order that has such a
name (a custom shaft seal) is marked `"custom": true` on its entry in the brief.

**Family.** The family of a body (bearing, seal, screw, nut, washer, key, retaining_ring, o_ring, dowel, gear,
power_screw) is, in this order: `family` of its entry in `brief.json`; the family of its designation's catalogue row; gear
data in the name; the last words of the name (`Socket head screw`, `Deep groove ball bearing`, `Lead screw`, `Shaft seal`).
Only the head noun counts, so `Screw cover`, `Sealing plate`, `Gearbox housing` and `Keyed hub` have no family. A lead screw
is a `power_screw`, not a fastener: it gets no tool-access check. Set `family` in `brief.json` to override any of these.

### Parts

`fab_agent.assembly.parts` builds simplified standard parts from catalogue dimensions: rolling bearing, screw, nut, washer,
parallel key, retaining ring, radial shaft seal, O-ring, dowel pin and gear bodies (tip cylinder or cone, no teeth). Each is
built with its axis along +Z in a documented frame (see the module's docstring) and moved with
`place(part, at, axis, roll)`. `from_catalogue(row)` builds the part for a catalogue row.

### Queries

`pixi run fab assembly query DIR QUERY`, with bodies selected by full name or by position (`7` selects 7.1, 7.2, ...):

| Query | Answers |
|---|---|
| `list` | the bodies and their volumes |
| `measure --body B` | axis, length, diameters and cylinders of a body |
| `interference [--bodies A,B]` | pairs of bodies sharing volume |
| `contacts [--tol T]` | pairs closer than T mm |
| `sweep-rotate --bodies A,B --point X Y Z --axis X Y Z` | first collision during a full turn |
| `sweep-translate --bodies A,B --direction X Y Z --distance D` | first collision along a straight move |
| `removal --body B` | straight directions in which B slides out |
| `tool-access --body B [--tool-length L]` | whether the room above a screw head is free |

Moves are tested in steps, so two limits apply:

- **Translations** are sampled every `step` mm (default 1; `--step`, or `options.step` in the brief). Features whose
  thicknesses along the motion add up to less than `step` can be passed without a collision being seen: a 0.5 mm shim
  through a 1 mm wall is caught at 1 mm, not necessarily at 2 mm. Lower `step` for thin shims and walls.
- **Rotations** are sampled so that the arc between two samples at the largest radius of the moving bodies (measured from
  the bounding boxes) is at most `step` mm, and never fewer than `rotation_steps` (36) samples; the number of samples
  added for a large radius is capped at 720. What is guaranteed is that a feature thicker than the arc step, seen at that
  radius, is caught; a thinner one can slip between two samples, as in a translation. When the cap makes the arc larger
  than `step`, the result's message and its `sampling` field give the arc actually used (`steps`, `arc_step`, `radius`),
  and `sweep-rotate` prints the same; raise `rotation_steps` to sample more finely.

## What the checks look at

| Check | Passes when |
|---|---|
| `solids_valid` | every body is exactly one valid closed solid with positive volume (a compound of several solids fails) |
| `names_format` | every name follows the format above |
| `parts_complete` | the bodies match the brief's parts list: positions, names, quantities, designations |
| `interference` | no two bodies share volume, apart from the geometric waivers below |
| `designations` | every body of a catalogue family has a designation, or its position is marked `custom` in the brief |
| `catalogue_dims` | each designated standard part has the catalogue's dimensions |
| `connected` | every solid piece of every body touches the rest over a face contact (not an edge or a point) within `contact_tolerance` (0.01 mm), so nothing floats |
| `rotation:NAME` | the members turn a full turn without collision |
| `translation:NAME` | the members travel the stroke without collision |
| `gears:A-B` | tip diameters, centre distance and axes match z, m_n, beta and the profile shifts x: parallel axes and at least half the narrower face width overlapping axially for cylindrical pairs; for bevel pairs the pitch-cone apexes coincide and the shaft angle is delta1 + delta2 |
| `disassembly` | every body can be taken out by straight moves, at most two segments each, or, for a retaining ring or O-ring, by spreading; the order is written to `checks.json` and the assembly order is its reverse |
| `tool_access:NAME` | each screw has room above its head for a driver |
| `double_fits[:BODY]` | no part is located twice in one direction, and none is centred twice (see below) |
| `required_motion:NAME`, `unintended_motion[:BODY]` | each declared motion is feasible, and with the housing held nothing else can move (see below) |
| `bearing_support:AXIS` | each axial direction of a rotating member is held by exactly one bearing, as the declared arrangement says |
| `seats:ring:`, `seats:key:`, `seats:seal:`, `seats:o_ring:`, `seats:shaft_nut:` | retaining rings, keys, shaft seals, O-rings and shaft nuts sit in seats of standard size |
| `abutments:BEARING` | every shoulder, spacer and cover against a bearing is within the catalogue's abutment limits and touches one ring |
| `screw_joints:POS` | each screw has the thread engagement its receiving material needs (or a nut) and passes through medium clearance holes |

`catalogue_dims` fails for a part it could not compare (the catalogue row gives no dimension measurable on the body) and
for a part the brief calls standard that has no catalogue row; it never passes by comparing nothing.

**Overlap waivers.** These overlaps are part of a design, and only within these limits:

- *Gear mesh*: the tip bodies of a declared pair overlap by at most 2.25 m_n radially, with parallel axes (cylindrical) or
  a common apex (bevel). 2.25 m_n is the whole depth of a tooth space, addendum 1.0 m_n plus dedendum 1.25 m_n. Two
  meshing tip cylinders nominally overlap 2 m_n (one addendum each), so the waiver leaves 0.25 m_n, the root clearance, as
  margin. Tip diameters follow d_a = m_n (z / cos(beta) + 2 + 2 x), and the centre distance is the working one for the
  profile shifts, from inv(alpha_wt) = 2 tan(alpha_n) (x1 + x2) / (z1 + z2) + inv(alpha_t). Give x per gear in the name
  (`x = 0.5`) or as `x1`, `x2` in the brief. The two gears of an external helical pair have opposite hands: give the
  left-hand gear a negative `beta`; two negative angles fail, two positive ones pass with a warning. The simplified bevel
  body has its pitch-cone apex on the axis at (z m / 2) / tan(delta) beyond its large end face.
- *Thread*: a screw or nut overlaps only a part with a hole coaxial to it within 0.1 mm, only in the annulus between the
  hole radius and the nominal radius, where the hole radius is at least the nominal radius minus (0.6 P + 0.05 mm), P
  being the ISO coarse pitch from the nominal diameter, and at most the nominal radius plus 0.05 mm. The overlap must lie inside the hole's axial extent, so a screw longer than
  a blind hole fails, and its volume may not exceed that of the annulus over the engaged length. A screw 1.5 mm off the
  hole axis, a hole smaller than the minor diameter, or a screw buried in solid material below a shallow hole fails.
- *Press fit*: a dowel overlaps its coaxial hole by at most 0.05 mm radially, inside the hole's axial extent and within
  the volume of that annulus.
- *O-ring squeeze*: at most 35 % of the ring's volume per neighbour.

Each result has a status (`pass`, `fail`, `skip`), the bodies involved and, on failure, a hint.

## Machine-design checks

These six checks read the brief (`housings`, `axes`, `motions`, `arrangements`, `material` of a part), the catalogue and the
contacts between the bodies. They share one model of how the bodies touch (`fab_agent/assembly/mechanics.py`):

- A **plane contact** is a pair of planar faces within `contact_tolerance`. It is frictionless: a part can push its
  counterpart only along the face normal. A retaining ring also holds a face that stands off by up to the groove play
  (groove width - ring thickness) + 0.05 mm, when the ring rests on the far groove wall.
- A **cylinder fit** is an external and an internal cylinder of the same radius on one axis. It centres a part radially and
  never locates it axially, so an outer ring sliding in a bore is not joined to the housing along the axis.
- A **rigid join** is a thread (screw or nut in a tapped hole or on a thread, hole radius within a thread depth of the
  nominal) or a press fit (dowel pin, shaft seal in its bore). An O-ring is one piece with the part that carries its groove.
  The housing parts and everything rigidly joined to them are the ground.
- A **rolling bearing** is two rings. A contact on its end face belongs to the inner ring inside the pitch circle (radius
  (d + D) / 4) and to the outer ring outside it. The rings are locked against each other in every motion except the turn
  about the bearing axis.

### `double_fits`

A part is *located* in a direction when one of its faces rests against a counterpart that blocks it that way. It is located
twice when two stops in the same direction are different planes of one counterpart, or are two counterparts whose own pushes
along that direction reach a common body (the housing, for example). Over-located parts bind or load their bearings: with
tolerances only one of the two stops really bears.

- Direction counts: a floor (-z) and a side wall (-x) are not a double fit. Every direction that a plane contact has as its
  normal is tested.
- Screws, nuts, washers, shaft nuts, shims, spacers, adjusting rings, shaft seals, O-rings and keys never locate: they are
  not tested as located parts, and are not counted as stops. A retaining ring passes the stop to the part it pushes. A
  bearing's rings are tested one by one.
- Radial: a part with two coaxial centring fits of different radii whose counterparts are the same body, the same rigid group
  or both ground. Bearings, seals, rings and fasteners are not centring fits.

Fix: leave one of the two stops clear by 0.5 mm or more (a cover that presses a bearing outer ring with a spigot stands off
its housing face by 0.5 mm), or make one a set of shims, so one stop is adjustable. A floating bearing's outer ring has no
axial stop; a clamped one is a second locating bearing.

### `required_motion` and `unintended_motion`

With the housing held, each rigid group (bodies joined by threads and press fits) is a rigid body with a twist (velocity and
turn). Every contact point says the counterpart may move away along the contact normal and not into it; the check solves
linear programs (scipy `linprog`) on these inequalities. Bearings are joints: the inner ring may turn about the bearing axis
relative to the outer, a ring fitted on a shaft or in a bore turns with it, and a power screw (family `power_screw`, thread
`[Tr 20x4]` in the name) in its nut (family `nut`: name the carriage `Lead nut`, or `family: nut` in the brief) is coupled
by its lead.

- `required_motion:NAME`: each declared `rotate` is feasible in both senses and each `translate` in its direction, with the
  declared reference group (the biggest member) moving as declared and the others free. A blocked motion names the contacts.
- `unintended_motion`: for every group, in every one of the six twist components in both senses, with the declared motions
  of the reference removed, a linear program looks for a motion. A found free motion is probed: the moving bodies are moved
  by 2 mm of their largest displacement. If they hit something on the way it is **play** (clearance in a hole, a floating
  bearing's gap) and passes; if nothing is hit the part is **loose** and fails. A ring, washer, shim or spacer may turn about
  its own axis. At most 48 free motions are probed; when there are more, the check is skipped with the count of the
  motions left unprobed, never passed.

Fix: give the loose part a stop on each side it can move toward (shoulder, ring, spacer, nut, key), lock a hub against
turning with a key, or close the gap to under 2 mm. Without a housing in `housings`, the check is skipped.

### `bearing_support`

Needs `arrangements` in the brief: one entry per rotating member (an entry of `axes`) with `type`:

| Type | Passes when |
|---|---|
| `locating_floating` | exactly one bearing holds both axial directions, or two bearings next to each other (touching, or against one spacer or housing rib) hold one direction each; the others hold none, and each keeps one ring free of axial stops |
| `cross_located` | each axial direction is held by exactly one bearing, and not the same one |
| `adjusted_O` | as cross-located, plus an adjusting element (shims, a spacer, a shaft nut or an adjusting ring) in the path of the inner rings or of the outer rings |
| `adjusted_X` | the same: the element may be on either side |
| `thrust` | exactly one bearing holds the axial `direction` and not the opposite one; the opposite is held by at most one other |

A bearing holds a direction when the shaft can push its inner ring that way (a shoulder, ring or nut on the shaft) and its
outer ring can push the ground that way (a housing shoulder, or a cover that screws to the housing). A retaining ring that
rests on the far wall of its groove holds a face across the groove play. Without `arrangements` the check is skipped, listing
the bearings. Fix: shoulder or ring on the inner ring plus a stop on the outer ring for the direction a bearing must hold;
none on the outer ring of a floating bearing.

### `seats`

- Retaining ring: the groove (a cylinder of the carrying part on the ring's axis) has the catalogue's groove diameter `d2`
  and, where the catalogue gives it, the groove width `groove_width` (within `dimension_tolerance`); the ring fits (groove
  width >= ring thickness).
- Key: between a shaft and a hub on one axis; section b x h standard for the shaft diameter (DIN 6885-1 table in
  `rules.py`), keyway depths t1 (shaft) and t2 (hub) equal to the catalogue's `t1`, `t2`, or the standard's when the row has
  none; the key is not longer than the hub.
- Shaft seal: on a shaft of its bore diameter, over its full width, and in a bore of its outside diameter.
- O-ring: its squeeze (the cross-section's penetration into the two surfaces that hold it, in percent of the cross-section)
  lies in the catalogue row's `squeeze_min` to `squeeze_max`. Without the range the ring is skipped.
- Shaft nut (a nut threaded on a rotating member): locked by a lock washer with a tab against it (a washer named lock or tab
  washer, or with a designation MB, MBL, DIN 5406 or DIN 462), by a lock or jam nut against it, or by something else the
  brief declares with `locking: true` on the nut (or on a locking element touching it). A plain washer does not lock.

### `abutments`

For each bearing whose catalogue row has `shaft_abut_min`/`shaft_abut_max` (the maker's d_a min/max) or
`bore_abut_min`/`bore_abut_max` (D_a min/max): a part against the inner ring abuts on a diameter (twice its largest contact
radius) within d_a min..d_a max; a part against the outer ring abuts from a diameter (twice its smallest contact radius)
within D_a min..D_a max. A part that bears on both rings fails: it reaches across the gap and rubs the ring that turns.
Without a catalogue or without limits the bearing is skipped. Fix: give the shoulder, spacer or cover the abutment diameter
the maker lists, with a recess where it would reach the other ring.

### `screw_joints`

- Thread engagement of a screw in a tapped part, in screw diameters d, by the part's `material` in the brief:
  **steel 1.0 d, cast iron 1.3 d, aluminium 2.0 d** (within the ranges of the Bossard manual table under Fasteners below). Another material,
  or none, is skipped, not passed. A screw whose thread a nut carries needs the nut's engaged height to be at least 0.8 d
  (ISO 4032 and 4033 heights run from 0.8 d to 0.93 d); no depth rule applies then. A nut that only locks is exempt: a thin
  nut (designation ISO 4035, DIN 439 or DIN 936), or a nut whose name or brief `role` says jam, lock or thin. A screw threaded into nothing and
  carrying no nut fails.
- A hole that a screw passes through without being threaded in it must lie in the ISO 273 clearance range of the thread, from
  the fine to the coarse series (M3 3.2 to 3.6, M4 4.3 to 4.8, M5 5.3 to 5.8, M6 6.4 to 7.0, M8 8.4 to 10, M10 10.5 to 12, M12 13 to
  14.5, M16 17 to 18.5, M20 21 to 24, M24 25 to 28, M30 31 to 35; medium series M6 6.6, M8 9, M10 11; the table is in `rules.py`,
  from the ISO 273 chart of Albany County Fasteners; Machinery's Handbook agrees with the medium series), within 0.05 mm. A
  hole wider than the screw head is a counterbore and is not judged. Washers are standard parts with their own holes and are
  left out. Threads without a tabulated size are skipped.

Fix: a longer screw or a deeper hole, a thread insert, or a nut; drill the clamped holes to an ISO 273 clearance.

Materials are named in the brief: `{"pos": "2", "name": "Housing", "material": "cast iron"}`.

## Design rules

These are the machine-design habits the checks cannot see. Apply them while designing, and say in the hand-in which ones the
design relies on.

**Bearings and shafts**

- A shaft needs two radial supports. Use one locating bearing that holds the shaft in both axial directions and one floating
  bearing that lets it grow with temperature; or two bearings set against each other with adjustable preload.
- Each axial direction is located by exactly one path. A second path over-constrains the shaft and loads the bearings.
- The ring that turns relative to the load gets the tight fit (a rotating shaft under a steady load: the inner ring); the
  other ring gets a sliding or transition fit. Both rings are tight only when the direction of the load is indeterminate or
  the load is heavy shock. A loose fit on the ring that turns relative to the load lets it creep and wear its seat. (SKF,
  *Bearing Installation and Maintenance Guide*, 2019: "Fitting practice"; tables 2 and 5.)
- Seats have tolerance zones chosen for the load and the bearing, not just "the bearing's class": for ball bearings under
  normal load on a steel shaft SKF lists k5 or m5 on the shaft (by load and diameter), and H7 or J7 in the housing (J7 where the
  outer ring should not be displaced easily, H7 where it may slide, H6 or G6 for a floating bearing that must move). Take the
  zone for the actual load and diameter from the maker's table (SKF tables 2 and 5, or the maker's catalogue).
- Seats also have form and runout tolerances: cylindricity 1 to 2 IT grades finer than the diameter tolerance (a seat
  machined to m6 gets IT5 or IT4), and for the shoulder a rectangularity (face runout) at least one IT grade finer than the
  diameter tolerance of its seat. (SKF, same guide, "Tolerances for cylindrical form" and "Tolerance for perpendicularity".)
- Every pressed bearing ring rests against a shoulder machined square to the seat. The shoulder is higher than the ring's
  corner radius (the fillet in the corner of the seat must clear that radius) and lower than the ring's radial section
  height, so a puller can reach the ring. The maker's abutment limits are the rule: the smallest shaft shoulder diameter
  d_a and the largest housing shoulder diameter D_a, and the largest fillet radius r_a, listed for each bearing designation in
  the maker's catalogue. A shoulder too small does not support the ring; one too large rubs the seal or shield.
- A shoulder or a retaining ring locates the ring, never the interference fit alone.
- A cover or ring that locates the outer ring of a locating bearing touches the outer ring only.
- The floating bearing keeps one ring free to slide at all times: a sliding fit on the ring that has the stationary load, no
  housing shoulder next to its outer ring, and an axial gap between its inner ring and the shaft shoulder or ring that is larger
  than the shaft's thermal and tolerance growth. Leave the room in the model. (SKF, same guide, "non-locating bearing".)

**Fits and tolerances**

- No double fits: a surface fits one mating surface. Where a second surface would also mate, leave it clear by 0.5 mm or more.
- Between a spigot and its bore choose a locating fit once, then give other features plain clearance.
- Gears and hubs on a shaft are located by a shoulder on one side and a nut, ring or spacer on the other.

**Sealing**

- Every shaft exit has a seal: a radial shaft seal (lip toward the fluid) in a bore with a lead-in chamfer, running on a
  hardened shaft surface that is plunge-ground (ground without feed, so without lead), not turned. SKF's data sheet for its
  radial shaft seals (HMS5/HMSA10) gives h11, Ra 0.2 to 0.8 um, Rz 1 to 5 um, at least 45 HRC and a non-oriented finish,
  preferably plunge-ground (DIN 3760, ISO 6194-1); other makers differ (Merkel RPM 41: about 60 HRC, Ra up to 0.6 um), so take
  the figures from the data sheet of the seal chosen. The shaft needs a chamfer or lead-in where the seal is pushed on, and a
  surface that does not carry a keyway or a groove under the lip. Add a dust lip where dirt is outside.
- Flat joints that hold fluid get an O-ring in a groove or a gasket; an O-ring groove is about 20-30% shallower than the
  cross-section, so the ring is squeezed.
- Breathe sealed housings with a vent.

**Retention**

- A retaining ring sits in a groove cut to the catalogue's groove diameter and width. Leave room for pliers. External rings
  (on a shaft) and internal rings (in a bore) are different parts: `parts.retaining_ring(..., internal=True)` builds the
  internal one.
- A stamped ring has a sharp face and a slightly rounded face. Which face goes against the load is the ring maker's
  instruction for that ring: the Seeger-Orbis and Rotor Clip pages read for this guide do not state it, and secondary sources
  disagree, so do not assume it; read the maker's data sheet and install as it says. What the makers do state: the part that
  presses on the ring should have a sharp, square abutting edge for the best load support (Rotor Clip, *Technical
  Considerations for the Selection of Retaining Rings*), and where sharp-edged rings are used the groove edge on the load side
  may be rounded at about 10 % of the ring thickness (Seeger-Orbis, design details).
- A key sits in a keyway in the shaft and the hub. It is shorter than the hub, with rounded ends or a flat end that does not
  reach the hub's face. The shaft's keyway ends before any bearing seat.
- Hold each part by one method per direction: a ring, a shoulder or a screw, not a fit alone.

**Fasteners**

- Clearance holes are about 10% over the nominal diameter (6.6 mm for M6, medium series). A tapped hole in a blind boss has
  the thread, then runout, then the drill point: allow depth for all.
- Thread engagement of a screw in a tapped hole: the Bossard "Manual of Fastening Technology" (8th ed., Table 2.3, "Minimum
  screw-in depths in blind hole threads", source Roloff/Matek, printed page 20) gives, by screw strength class, 0.8 to 1.2 x d in
  steel, 1.3 to 1.5 x d in cast iron, 1.6 to 2.2 x d in cast aluminium alloys and 0.8 to 1.6 x d in wrought ones; 2.5 x d in soft
  metals and plastics; fine threads need about 25 % more; its VDI 2230 example takes 2 x d for a 10.9 screw in aluminium. Other
  published rules differ (a materials-supplier table gives 1, 1.5 and 2 x d; Tameson's chart gives 1.0 to 1.5, 1.5 to 2.0 and
  2.0 to 2.5 x d for steel, cast iron and aluminium): use the longer value when unsure.
- Use as few screw sizes as the loads allow. Use the same screw for every position of a pattern.
- Use at least two dowel pins on every split housing or removable cover that must return to the same place; two pins, at
  opposite corners, not three.
- Leave an edge distance of at least 1.5 x d, measured from the hole centre to the edge of the part (steel structures use
  1.2 x the hole diameter as the minimum, EN 1993-1-8 table 3.3, which is not a margin for a tapped or printed part).

**Assembly and service**

- Every part goes in by a straight motion, or two. The order of assembly is the reverse of the order of disassembly the check
  prints. If a part needs a third motion, split a housing or move a joint.
- Each screw has a clear cylinder over its head for the driver: head diameter wide, 40 mm long by default.
- A part that has to be pressed is accessible to a press along its axis.
- Elastic parts (rings, O-rings, seals) go in first or last, never trapped behind rigid parts.
- Retaining rings and O-rings come off by spreading them over the part that carries their groove, so the disassembly
  check does not slide them straight past it. It takes such a ring out when a tool can reach it: `tool_length` (40 mm)
  of free room along the ring's axis on one side of it, over the ring's own annulus, apart from the part carrying its
  groove. A ring covered on both sides (by a sleeve or a hub that has to stay in place) is not removable and fails.
  The carrying part itself is left out of that test, so a ring trapped between two collars of its own shaft still
  passes: keep the room beside a ring free of collars on at least one side.

**Cast parts**

These apply only to cast housings, with the process named; skip them for machined, printed or sheet parts.

- Sand-cast aluminium: walls of at least about 2.5 mm (0.10 in), usually more for a housing; sand-cast grey iron: at least
  about 7 mm for parts up to 500 mm long, more for larger parts. Keep walls uniform; change a thickness by up to 2:1 with a
  fillet and by more with a taper of at most 1 in 4. (engineersedge.com, *Design for Sand Casting*; NPTEL, *Casting design*.)
- Draft of 1 to 2 degrees on faces that leave the pattern, fillets on inside corners, and few ribs meeting at one point
  (hot spots). Ask the foundry for the figures of its alloy and pattern.
- Machine only the faces that mate: bearing bores, seal bores, joint faces and screw seats.

## Workflow

1. Read the written brief. List what must move, what loads act, what mates with what, and every standard part.
2. Look up each standard part's catalogue row; if none, find the maker's data sheet and record the value and its source.
3. Plan: axes, supports, the order of assembly, the seals, the retention of each part.
4. Write `brief.json` (the schema is printed by `fab assembly rules`) and `assembly.py` using `fab_agent.assembly.parts`.
5. Run `pixi run fab assembly check DIR`. Read every failure and its hint. Use `fab assembly query` to measure.
6. Fix the design, not the brief, and repeat from 5 until `clean` is true.
7. Hand in `assembly.step` with the parts list, the rules the design relies on, and the checks that were skipped and why.
