import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes several minutes (measures many assets)")


@pytest.fixture(scope="session")
def sliced_probe(tmp_path_factory):
    """The hole-plate probe sliced for the A1: shared by the geometry and protocol smoke tests."""
    from test_sim_geometry import slice_probe
    tmp = tmp_path_factory.mktemp("probe")
    return slice_probe(tmp, [])
