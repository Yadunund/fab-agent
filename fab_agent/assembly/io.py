"""STEP assembly files: write named solids into one file, read them back with their names.

Names are stored as the STEP product names, so they survive a round trip exactly, spaces included.
"""

from __future__ import annotations

import copy
from pathlib import Path

from build123d import Compound, Shape, Solid, export_step
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool


def _solids_of(shape: Shape) -> list[Solid]:
    return list(shape.solids())


def export_assembly(bodies: list[Shape] | dict[str, Shape], path: str | Path) -> Path:
    """Write the bodies to ONE STEP file. Each body keeps its name: its `label`, or the key when a dict is given.

    A body must be a single solid, or a compound of solids that is stored as one named body.
    """
    items = list(bodies.items()) if isinstance(bodies, dict) else [(b.label, b) for b in bodies]
    names = [n for n, _ in items]
    if any(not n for n in names):
        raise ValueError("every body needs a name (its label)")
    if len(set(names)) != len(names):
        raise ValueError("body names must be unique: " + ", ".join(sorted({n for n in names if names.count(n) > 1})))
    children = []
    for name, body in items:
        solids = _solids_of(body)
        if not solids:
            raise ValueError(f"{name!r} holds no solid")
        one = copy.copy(solids[0]) if len(solids) == 1 else Compound(children=solids)
        one.label = name
        children.append(one)
    root = Compound(children=children, label="assembly")
    path = Path(path)
    if not export_step(root, str(path)):
        raise RuntimeError(f"could not write {path}")
    return path


def _name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def read_names(path: str | Path) -> list[str]:
    """The names of the bodies in a STEP file, in file order, read through the XCAF document."""
    return list(load_assembly(path))


def load_assembly(path: str | Path) -> dict[str, Shape]:
    """Read a STEP assembly back as {name: shape}. A body that holds several solids comes back as a Compound."""
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise ValueError(f"{path} is not a readable STEP file")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    out: dict[str, Shape] = {}

    def walk(label: TDF_Label) -> None:
        if tool.IsAssembly_s(label):
            kids = TDF_LabelSequence()
            tool.GetComponents_s(label, kids)
            for i in range(1, kids.Length() + 1):
                walk(kids.Value(i))
            return
        ref = TDF_Label()
        target = ref if tool.IsReference_s(label) and tool.GetReferredShape_s(label, ref) else label
        shape = Shape.cast(tool.GetShape_s(label))
        name = _name(label) or _name(target)
        if not name:
            return
        solids = _solids_of(shape)
        if not solids:
            return
        out[name] = solids[0] if len(solids) == 1 else Compound(children=solids)
        out[name].label = name

    roots = TDF_LabelSequence()
    tool.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i))
    return out
