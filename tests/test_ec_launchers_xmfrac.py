"""
Test the ec_launchers fields read from XMFRAC, the X-mode power fraction of each gyrotron.

XMFRAC is not recorded on older shots (170000 in the OMAS comparison). Its NoData makes beam.mode
pure X-mode, as in OMAS, but beam.o_mode_fraction NoData, so a missing fraction is not served as a
measured one. Any other fetch error must raise.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer, NoData, simple_load

SHOT = 200000
XMFRAC_FIELDS = ["ec_launchers.beam.mode", "ec_launchers.beam.o_mode_fraction"]
GYROTRON_NAMES = ["LEIA", "LUKE"]
TIME = [0.1, 0.2, 0.3]


@pytest.fixture
def no_data():
    return NoData("%TREE-E-NODATA, No data available for this node")


def gyrotron_value(mds_path, time, xmfracs):
    if mds_path == ".ECH.NUM_SYSTEMS":
        return len(xmfracs)
    if mds_path.endswith("GYROTRON.NAME"):
        return GYROTRON_NAMES[int(mds_path.split(".")[2].removeprefix("SYSTEM_")) - 1]
    if mds_path.endswith("STAT"):
        return 1
    if mds_path.endswith("XMFRAC"):
        return xmfracs[[name[:3] for name in GYROTRON_NAMES].index(mds_path[-9:-6])]
    if mds_path.startswith("dim_of"):
        return np.asarray(time)
    return np.ones(len(time))


def gyrotron_raw_data(composer, ids_paths, time, xmfracs):
    """One active gyrotron per XMFRAC value, with every signal on the given time base."""
    raw_data = {}
    status, requirements = composer.resolve(ids_paths, SHOT, raw_data)
    while not all(status.values()):
        raw_data.update({req.as_key(): gyrotron_value(req.mds_path, time, xmfracs) for req in requirements})
        status, requirements = composer.resolve(ids_paths, SHOT, raw_data)
    return raw_data


@pytest.mark.parametrize(
    "time, xmfracs, modes, o_mode_fractions",
    [
        (TIME, [np.array([0.9, 0.75, 1.0])], [-1], [[0.1, 0.25, 0.0]]),
        (TIME, [np.array([0.0, 0.1, 0.2])], [1], [[1.0, 0.9, 0.8]]),
        (TIME, [np.array([0.9, 0.75, 1.0]), np.array([0.0, 0.1, 0.2])], [-1, 1], [[0.1, 0.25, 0.0], [1.0, 0.9, 0.8]]),
    ],
    ids=["x_mode", "o_mode", "two_gyrotrons"],
)
def test_xmfrac_recorded(time, xmfracs, modes, o_mode_fractions):
    composer = ImasComposer()
    results = composer.compose(XMFRAC_FIELDS, SHOT, gyrotron_raw_data(composer, XMFRAC_FIELDS, time, xmfracs))
    np.testing.assert_array_equal(results["ec_launchers.beam.mode"], modes)
    np.testing.assert_allclose(results["ec_launchers.beam.o_mode_fraction"], o_mode_fractions, atol=1e-15)


@pytest.mark.parametrize(
    "time, recorded, modes",
    [
        (TIME, [False], [-1]),
        ([0.1], [False], [-1]),
        (TIME, [False, False], [-1, -1]),
        (TIME, [True, False], [1, -1]),
    ],
    ids=["one_gyrotron", "single_time", "two_gyrotrons", "one_of_two_gyrotrons"],
)
def test_xmfrac_not_recorded(time, recorded, modes, no_data):
    """X-mode for beam.mode; NoData for beam.o_mode_fraction as soon as one gyrotron lacks XMFRAC."""
    xmfracs = [np.zeros(len(time)) if is_recorded else no_data for is_recorded in recorded]
    composer = ImasComposer()
    results = composer.compose(XMFRAC_FIELDS, SHOT, gyrotron_raw_data(composer, XMFRAC_FIELDS, time, xmfracs))
    np.testing.assert_array_equal(results["ec_launchers.beam.mode"], modes)
    assert results["ec_launchers.beam.o_mode_fraction"] is no_data


@pytest.mark.parametrize("ids_path", XMFRAC_FIELDS)
def test_xmfrac_fetch_error_raises(ids_path):
    composer = ImasComposer()
    error = ConnectionError("Error connecting to atlas.gat.com:8000")
    raw_data = gyrotron_raw_data(composer, [ids_path], TIME, [error])
    with pytest.raises(TypeError, match="ConnectionError"):
        composer.compose([ids_path], SHOT, raw_data)


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_xmfrac_not_recorded_on_old_shot():
    """170000 fires six gyrotrons without recording XMFRAC."""
    results = simple_load(XMFRAC_FIELDS, 170000)
    np.testing.assert_array_equal(results["ec_launchers.beam.mode"], [-1] * 6)
    assert isinstance(results["ec_launchers.beam.o_mode_fraction"], NoData)
