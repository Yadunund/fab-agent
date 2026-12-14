"""The job page's 3D view, the design's basis and view-only mode."""

import json

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from fab_agent.gcode_check import check
from fab_agent.job import JobStore
from fab_agent.printers.bambu import A1
from fab_agent.ui import create_app


@pytest.fixture
def job(sliced_probe, tmp_path):
    store = JobStore(tmp_path / "jobs")
    j = store.add(sliced_probe)
    store.save_report(j, check(j, "PLA", A1))
    return store, j


def glb_mesh(data: bytes):
    return trimesh.load(trimesh.util.wrap_as_stream(data), file_type="glb", force="mesh")


def test_glb_from_step_has_right_size_and_is_cached(job):
    from build123d import Box, export_step
    store, j = job
    export_step(Box(40, 20, 10), str(j.path.parent / "part.step"))
    client = TestClient(create_app(store.root, None, view_only=True))
    r = client.get(f"/job/{j.sha256}/model.glb")
    assert r.status_code == 200 and r.headers["content-type"] == "model/gltf-binary"
    size = np.ptp(glb_mesh(r.content).bounds, axis=0)
    np.testing.assert_allclose(sorted(size), [0.010, 0.020, 0.040], atol=1e-5)
    assert size[1] == pytest.approx(0.010, abs=1e-5)  # z-up became y-up
    cached = j.path.parent / "part.glb"
    stamp = cached.stat().st_mtime_ns
    assert client.get(f"/job/{j.sha256}/model.glb").content == r.content
    assert cached.stat().st_mtime_ns == stamp
    page = client.get(f"/job/{j.sha256}").text
    assert "<model-viewer" in page and 'integrity="sha384-' in page and 'crossorigin="anonymous"' in page


def test_glb_falls_back_to_the_mesh_in_the_job_file(job):
    store, j = job
    client = TestClient(create_app(store.root, None, view_only=True))
    r = client.get(f"/job/{j.sha256}/model.glb")
    assert r.status_code == 200
    assert 0.01 < max(np.ptp(glb_mesh(r.content).bounds, axis=0)) < 0.3


def test_no_source_is_404(job, tmp_path):
    import zipfile
    store, j = job
    bare = j.path.with_name("bare.gcode.3mf")
    with zipfile.ZipFile(j.path) as zin, zipfile.ZipFile(bare, "w") as zout:
        for item in zin.infolist():
            if not item.filename.startswith("3D/"):
                zout.writestr(item, zin.read(item.filename))
    j.path.unlink()
    client = TestClient(create_app(store.root, None, view_only=True))
    assert client.get(f"/job/{j.sha256}/model.glb").status_code == 404
    page = client.get(f"/job/{j.sha256}")
    assert page.status_code == 200 and "<model-viewer" not in page.text and "preview.png" in page.text


def test_design_basis_is_escaped_and_links_are_http_only(job):
    store, j = job
    (j.path.parent / "requirements.json").write_text(json.dumps({
        "part_name": "p", "summary": "<script>alert(1)</script> summary",
        "specs": [{"item": "<b>i</b>", "spec": "s", "value": "<img src=x onerror=alert(1)>", "source": "javascript:alert(1)"},
                  {"item": "i", "spec": "s", "value": "v", "source": "https://example.com/a?b=1&c=\"2\""},
                  {"item": "i", "spec": "s", "value": "v", "source": "assumed"}]}))
    page = TestClient(create_app(store.root, None, view_only=True)).get(f"/job/{j.sha256}").text
    assert "<script>alert" not in page and "<img src=x" not in page and "<b>i</b>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt; summary" in page
    assert 'href="javascript' not in page and "javascript:alert(1)" in page
    assert 'href="https://example.com/a?b=1&amp;c=&quot;2&quot;" rel="noopener noreferrer"' in page
    assert page.count('<span class="pill warn">assumed</span>') == 1


def test_view_only_cannot_approve_and_shows_no_button(job):
    store, j = job
    client = TestClient(create_app(store.root, None, view_only=True))
    page = client.get(f"/job/{j.sha256}").text
    assert "Approve and print" not in page and 'class="approve"' not in page and "<form" not in page
    assert "View only: approve in chat or in the terminal" in page and "view only" in page
    assert client.post(f"/job/{j.sha256}/approve", data={"sha256": j.sha256}).status_code == 403
    assert client.get("/api/status").json() == {"state": "view only"}
    assert store.approval(j) is None
    with pytest.raises(ValueError):
        create_app(store.root, None)


@pytest.mark.parametrize("text", ["{", "[]", "null"])
def test_unreadable_requirements_do_not_break_the_page(job, text):
    store, j = job
    (j.path.parent / "requirements.json").write_text(text)
    from fab_agent.ui import rests_on
    assert rests_on(j) == ""


def test_a_broken_step_file_falls_back_to_the_picture(job):
    store, j = job
    (j.path.parent / "part.step").write_text("not a STEP file")
    (j.path.parent / "part.glb").unlink(missing_ok=True)
    page = TestClient(create_app(store.root, None, view_only=True)).get(f"/job/{j.sha256}")
    assert page.status_code == 200 and "preview.png" in page.text


def resliced(store, src, out, name, at, edit=None):
    """A copy of a job in the store, sliced at another time and, with `edit`, to other G-code."""
    import hashlib
    import os
    import zipfile
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        gcode = f"; generated by Slicer 1.0 on 2026-01-01 at {at}\n".encode() + zin.read("Metadata/plate_1.gcode") + (edit or b"")
        for item in zin.namelist():
            data = {"Metadata/plate_1.gcode": gcode,
                    "Metadata/plate_1.gcode.md5": hashlib.md5(gcode).hexdigest().encode()}.get(item) or zin.read(item)
            zout.writestr(item, data)
    os.utime(out, (at, at))
    j = store.add(out)
    store.save_report(j, {"passed": True, "failures": [], "sha256": j.sha256})
    if name:
        (j.path.parent / "requirements.json").write_text(json.dumps({"part_name": name}))
    return j


@pytest.fixture
def versions(sliced_probe, tmp_path):
    """A holder sliced twice, then changed and sliced again; and two jobs without a name."""
    store = JobStore(tmp_path / "jobs")
    f = tmp_path / "part.gcode.3mf"
    return store, {"first": resliced(store, sliced_probe, f, "holder", 1000),
                   "again": resliced(store, sliced_probe, f, "holder", 2000),
                   "changed": resliced(store, sliced_probe, f, "holder", 3000, b"; changed\n"),
                   "nameless": resliced(store, sliced_probe, f, None, 4000),
                   "other nameless": resliced(store, sliced_probe, f, None, 5000)}


def test_the_list_has_one_entry_per_design_and_opens_its_latest_version(versions):
    store, jobs = versions
    page = TestClient(create_app(store.root, None, view_only=True)).get("/").text
    assert page.count(">holder</a>") == 1 and "2 versions" in page
    assert f'href="/job/{jobs["changed"].sha256}">holder</a>' in page
    assert jobs["first"].sha256 not in page and jobs["again"].sha256 not in page
    assert jobs["nameless"].sha256 in page and jobs["other nameless"].sha256 in page
    assert page.index(jobs["other nameless"].sha256) < page.index(jobs["nameless"].sha256) < page.index(jobs["changed"].sha256)


def test_a_design_page_steps_through_its_versions(versions):
    store, jobs = versions
    client = TestClient(create_app(store.root, None, view_only=True))
    old, new = jobs["again"].sha256, jobs["changed"].sha256
    latest = client.get(f"/job/{new}").text
    assert "Version 2 of 2" in latest and ">latest<" in latest
    assert f'<a href="/job/{old}" aria-label="Older version">' in latest and 'aria-label="Newer version"' not in latest
    older = client.get(f"/job/{old}").text
    assert "Version 1 of 2" in older and ">older version<" in older
    assert f'<a href="/job/{new}" aria-label="Newer version">' in older and 'aria-label="Older version"' not in older
    assert jobs["first"].sha256[:8] in older
    repeat = client.get(f'/job/{jobs["first"].sha256}').text
    assert "Version 1 of 2" in repeat and old[:8] in repeat
    alone = client.get(f'/job/{jobs["nameless"].sha256}').text
    assert "Version 1 of 1" in alone and 'aria-label="Version 1"' not in alone


def test_the_list_says_which_earlier_version_was_approved(versions):
    store, jobs = versions
    store.approve(jobs["first"], "person", "test", "simulated")
    page = TestClient(create_app(store.root, None, view_only=True)).get("/").text
    assert "approved: version 1" in page and ">approved</span>" not in page


@pytest.mark.parametrize("text", ["{", "[]", "null", "{}"])
def test_a_job_with_unreadable_requirements_is_still_listed(job, text):
    store, j = job
    (j.path.parent / "requirements.json").write_text(text)
    client = TestClient(create_app(store.root, None, view_only=True))
    assert j.sha256 in client.get("/").text
    assert client.get(f"/job/{j.sha256}").status_code == 200


def test_going_back_to_an_earlier_version_makes_it_the_latest(versions, sliced_probe, tmp_path):
    store, jobs = versions
    back = resliced(store, sliced_probe, tmp_path / "part.gcode.3mf", "holder", 6000)
    client = TestClient(create_app(store.root, None, view_only=True))
    assert f'href="/job/{back.sha256}">holder</a>' in client.get("/").text
    assert "Version 2 of 2" in client.get(f"/job/{back.sha256}").text
    assert "Version 1 of 2" in client.get(f'/job/{jobs["changed"].sha256}').text
