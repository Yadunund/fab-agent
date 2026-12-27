"""The cameras the dense stereo reads have their principal point in its own pixel convention."""
import struct

import pytest

from fab_agent.simasset import sfm


def model(cameras, model_id=1):
    out = struct.pack("<Q", len(cameras))
    for i, p in enumerate(cameras):
        out += struct.pack("<iiQQ4d", i + 1, model_id, 1280, 960, *p)
    return out


def test_only_the_principal_points_move(tmp_path):
    f = tmp_path / "cameras.bin"
    f.write_bytes(model([(1000.0, 1001.0, 640.0, 480.0), (900.0, 901.0, 639.0, 481.0)]))
    sfm.shift_principal_points(f, -0.5)
    assert f.read_bytes() == model([(1000.0, 1001.0, 639.5, 479.5), (900.0, 901.0, 638.5, 480.5)])


def test_a_camera_that_is_not_a_pinhole_is_refused(tmp_path):
    f = tmp_path / "cameras.bin"
    f.write_bytes(model([(1000.0, 640.0, 480.0, 0.1)], model_id=2))
    with pytest.raises(sfm.ColmapError, match="camera model 2"):
        sfm.shift_principal_points(f, -0.5)


def test_the_stereo_reads_the_shifted_cameras(tmp_path, monkeypatch):
    cameras = tmp_path / "dense" / "sparse" / "cameras.bin"
    cameras.parent.mkdir(parents=True)
    cameras.write_bytes(model([(1000.0, 1000.0, 640.0, 480.0)]))
    seen = []
    monkeypatch.setattr(sfm, "run", lambda args, log: seen.append((args[0], cameras.read_bytes())))
    sfm.dense_cloud(tmp_path / "dense", tmp_path)
    assert [a for a, _ in seen] == ["patch_match_stereo", "patch_match_stereo", "stereo_fusion"]
    assert all(b == model([(1000.0, 1000.0, 639.5, 479.5)]) for _, b in seen)
