"""Standard-parts catalogue: designation -> family and key dimensions, read from an SQLite file.

The file is given with `--catalog FILE` or the environment variable FAB_CATALOG. No catalogue ships with
fab-agent. By default the file holds a table or view `fab_parts`: one row per part, a `designation` column, a
`family` column, and one column per dimension in millimetres (empty where a dimension does not apply).

A catalogue with other table and column names is read through a JSON mapping file, given with
`--catalog-map FILE`, the environment variable FAB_CATALOG_MAP, or `<catalogue file>.map.json` next to it:

    {"sources": [
        {"table": "bearing_data", "designation": "code", "family": "bearing",
         "columns": {"d": "bore_mm", "outer": "outer_mm", "width": "width_mm"}, "scale": 1.0},
        {"table": "screws", "designation": "name", "family": {"column": "kind", "values": {"cap": "screw"}},
         "columns": {"d": "dia", "length": "len", "dk": "head_dia", "k": "head_h", "s": "key"}}
    ]}

`family` is a fixed family name, or {"column": ..., "values": {catalogue word: family}}. `scale` converts the
dimension columns to millimetres (25.4 for inches). SQLite column names ignore case, so no two names differ only by it.
A mapping that names a dimension the family does not have, or a column the table lacks, is an error (CatalogueError).

Families and their dimension names (millimetres):

    bearing         d bore, outer outside diameter, width; optional abutment limits: shaft_abut_min (the maker's d_a
                    min), shaft_abut_max (d_a max), bore_abut_min (D_a min), bore_abut_max (D_a max). SQLite column names
                    ignore case, so the maker's d_a and D_a get distinct names here
    seal            d shaft diameter, outer bore diameter, width         (radial shaft seal)
    screw           d nominal diameter, length under head, dk head diameter, k head height, s socket or key size
    nut             d nominal diameter, m height, s width across flats
    washer          d1 hole diameter, d2 outer diameter, h thickness
    key             b width, h height, length; optional t1 (keyway depth in the shaft), t2 (keyway depth in the hub)
    retaining_ring  d shaft diameter, s thickness, d2 groove diameter, outer outside diameter (optional);
                    groove_width (optional, nominal groove width m);
                    inner free inside diameter (optional; its presence marks an internal ring, whose d2 is the
                    groove diameter in the bore)
    o_ring          d1 inside diameter, cs cross-section; optional squeeze_min, squeeze_max (compression of the
                    cross-section, percent)
    dowel           d diameter, length
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from fab_agent.assembly.names import normalise_designation

FAMILIES = ("bearing", "seal", "screw", "nut", "washer", "key", "retaining_ring", "o_ring", "dowel")
DIMENSIONS = {
    "bearing": ("d", "outer", "width", "shaft_abut_min", "shaft_abut_max", "bore_abut_min", "bore_abut_max"),
    "seal": ("d", "outer", "width"),
    "screw": ("d", "length", "dk", "k", "s"), "nut": ("d", "m", "s"), "washer": ("d1", "d2", "h"),
    "key": ("b", "h", "length", "t1", "t2"),
    "retaining_ring": ("d", "s", "d2", "outer", "inner", "groove_width"),
    "o_ring": ("d1", "cs", "squeeze_min", "squeeze_max"), "dowel": ("d", "length"),
}
DEFAULT_MAPPING = {"sources": [{"table": "fab_parts", "designation": "designation", "family": {"column": "family"}}]}


@dataclass(frozen=True)
class CatalogPart:
    designation: str
    family: str
    dims: dict[str, float]


class CatalogueError(RuntimeError):
    pass


class Catalogue:
    def __init__(self, parts: list[CatalogPart]):
        self.parts = parts
        self._index: dict[str, list[CatalogPart]] = {}
        for p in parts:
            self._index.setdefault(normalise_designation(p.designation), []).append(p)

    def lookup(self, designation: str) -> CatalogPart | None:
        """The part with this designation. A designation without its standard prefix (`M6x20`) matches when
        exactly one catalogue row ends with it."""
        key = normalise_designation(designation)
        if key in self._index:
            return self._index[key][0]
        tails = [rows[0] for k, rows in self._index.items() if k.endswith(key) and len(key) >= 3]
        return tails[0] if len(tails) == 1 else None

    @classmethod
    def open(cls, path: str | Path | None = None, mapping: str | Path | dict | None = None) -> "Catalogue | None":
        """Read the catalogue at `path` (or $FAB_CATALOG). None when no catalogue is configured."""
        path = path or os.environ.get("FAB_CATALOG")
        if not path:
            return None
        path = Path(path)
        if not path.is_file():
            raise CatalogueError(f"catalogue file {path} does not exist")
        mapping = mapping or os.environ.get("FAB_CATALOG_MAP")
        if mapping is None and path.with_name(path.name + ".map.json").is_file():
            mapping = path.with_name(path.name + ".map.json")
        if isinstance(mapping, (str, Path)):
            mapping = json.loads(Path(mapping).read_text())
        return cls(read_parts(path, mapping or DEFAULT_MAPPING))


def _column(row, name: str, table: str, what: str):
    if name not in row.keys():
        raise CatalogueError(f"table {table!r} has no {what} column {name!r}; its columns are {', '.join(row.keys())}")
    return row[name]


def read_parts(path: Path, mapping: dict) -> list[CatalogPart]:
    if not isinstance(mapping, dict) or not isinstance(mapping.get("sources"), list) or not mapping["sources"]:
        raise CatalogueError("the catalogue mapping needs a non-empty list `sources`")
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error as err:
        raise CatalogueError(f"cannot open catalogue {path}: {err}") from err
    con.row_factory = sqlite3.Row
    out: list[CatalogPart] = []
    try:
        for src in mapping["sources"]:
            table = src.get("table")
            if not table:
                raise CatalogueError("every source of the catalogue mapping needs a `table`")
            try:
                rows = con.execute(f'SELECT * FROM "{table}"').fetchall()
            except sqlite3.Error as err:
                raise CatalogueError(f"cannot read table {table!r} of {path}: {err}") from err
            scale = float(src.get("scale", 1.0))
            fam = src.get("family", "family")
            dim_cols = src.get("columns")
            for row in rows:
                keys = row.keys()
                des = _column(row, src.get("designation", "designation"), table, "designation")
                if des is None:
                    continue
                if isinstance(fam, dict):
                    word = _column(row, fam.get("column", "family"), table, "family")
                    family = fam.get("values", {}).get(word, word)
                else:
                    family = fam
                if dim_cols is None:
                    dims = {k: row[k] for k in keys}
                else:
                    known = DIMENSIONS.get(str(family))
                    bad = [n for n in dim_cols if known is not None and n not in known]
                    if bad:
                        raise CatalogueError(f"table {table!r}: {', '.join(map(repr, bad))} are not dimensions of a "
                                             f"{family} (they are {', '.join(known)})")
                    dims = {name: _column(row, col, table, f"dimension {name!r}") for name, col in dim_cols.items()}
                out.append(CatalogPart(str(des), str(family),
                                       {k: float(v) * scale for k, v in dims.items() if isinstance(v, (int, float))}))
    finally:
        con.close()
    return out
