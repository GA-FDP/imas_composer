"""
Tests for fetch_requirements, which fetches through toksearch, and for
save_mapped_data and load_mapped_data, which store mapped IDS data in a file.

The dedup, pass-through and save/load tests monkeypatch fetch_many_from_req or
use made-up data and run anywhere.  The remaining tests fetch real data and are
skipped when toksearch is not installed.
"""

import importlib.util
import inspect

import awkward as ak
import pytest
import numpy as np

from MDSplus.connection import MdsIpException

from imas_composer import ImasComposer, NoData, simple_load, save_mapped_data, load_mapped_data
from imas_composer.core import Requirement
from imas_composer.fetchers import COMPOSER_OPTIONS, fetch_requirements, fetch_many_from_req

from tests.conftest import REFERENCE_SHOT


TOKSEARCH_INSTALLED = importlib.util.find_spec("toksearch") is not None

requires_toksearch = pytest.mark.skipif(
    not TOKSEARCH_INSTALLED, reason="toksearch is not installed"
)


@pytest.fixture
def recorded_fetch(monkeypatch):
    """Replace fetch_many_from_req with a recorder, returning the list of call args."""
    calls = []

    def _record(reqs):
        calls.append(reqs)
        return {req.as_key(): {'data': np.ones(3), 'times': np.arange(3), 'rarray': np.ones(20)}
                for req in reqs}

    monkeypatch.setattr("imas_composer.fetchers.TOKSEARCH_AVAILABLE", True)
    monkeypatch.setattr("imas_composer.fetchers.fetch_many_from_req", _record)
    return calls


def test_requirements_passed_through_unmodified(recorded_fetch):
    """fetch_requirements hands the deduplicated reqs straight to fetch_many_from_req."""
    req = Requirement("BT", REFERENCE_SHOT, "__ptdata__")

    fetch_requirements([req])

    assert len(recorded_fetch) == 1
    assert recorded_fetch[0] == [req]


def test_duplicate_requirements_fetched_once(recorded_fetch):
    """Requirements sharing an as_key() are fetched a single time."""
    reqs = [Requirement("BT", REFERENCE_SHOT, "__ptdata__")] * 3

    result = fetch_requirements(reqs)

    assert len(recorded_fetch) == 1
    assert len(recorded_fetch[0]) == 1
    assert len(result) == 1


@pytest.mark.parametrize("error, expected_type", [
    (ValueError("%TREE-E-NODATA, No data available for this node"), NoData),
    (MdsIpException("%MDSPLUS-E-Unknown, Error connecting to atlas.gat.com"), MdsIpException),
])
def test_failure_is_stored_in_band(monkeypatch, error, expected_type):
    """An in-band Exception from fetch_many_from_req is stored as NoData for missing data,
    other errors pass straight through."""
    def _fake_fetch_many(reqs):
        return {req.as_key(): error for req in reqs}

    monkeypatch.setattr("imas_composer.fetchers.TOKSEARCH_AVAILABLE", True)
    monkeypatch.setattr("imas_composer.fetchers.fetch_many_from_req", _fake_fetch_many)

    req = Requirement("\\EFIT01::TOP.MEASUREMENTS.SIGPASMA", REFERENCE_SHOT, "EFIT01")
    result = fetch_requirements([req])

    assert type(result[req.as_key()]) is expected_type
    assert str(result[req.as_key()]) == str(error)


def test_empty_requirements_returns_empty():
    """An empty requirement list short-circuits before the availability check."""
    assert fetch_requirements([]) == {}


TF_PATHS = ['tf.b_field_tor_vacuum_r.data', 'tf.b_field_tor_vacuum_r.time']


MAPPED_DATA = {
    'ece.channel.t_e.data': ak.Array([[1.0, 2.0, 3.0], [4.0]]),
    'ece.channel.name': ak.Array([["ECE01"], ["ECE02", "ECE03"]]),
    'charge_exchange.channel.ion.t_i.data': ak.Array([[1.0, None], None, [2.0]]),
    'equilibrium.time_slice.profiles_2d.psi': ak.Array([[[[1.0, 2.0]], []], [[[3.0]]]]),
    'equilibrium.time': np.linspace(0.1, 5.0, 4),
    'ec_launchers.beam.name': np.array(["LEIA", "LUKE"]),
    'equilibrium.vacuum_toroidal_field.r0': 1.6955,
    'ece.channel.identifier': 40,
    'summary.ids_properties.comment': "Shot comment",
    'equilibrium.vacuum_toroidal_field.b0': np.float64(-2.0),
    'ec_launchers.beam.mode': np.int16(-1),
    'mse.channel.polarisation_angle.data': NoData("%TREE-E-FOPENR"),
}


@pytest.fixture
def mapped_file(tmp_path):
    """File holding MAPPED_DATA, saved for REFERENCE_SHOT, at a path save_mapped_data must not extend."""
    path = tmp_path / "mapped"
    save_mapped_data(MAPPED_DATA, REFERENCE_SHOT, path)
    return path


def assert_mapped_value_equal(actual, expected):
    """Compare one mapped value, type included; NoData compares by its message."""
    assert type(actual) is type(expected)
    if isinstance(expected, NoData):
        assert str(actual) == str(expected)
    elif isinstance(expected, ak.Array):
        assert actual.type == expected.type
        assert ak.to_list(actual) == ak.to_list(expected)
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("ids_path", list(MAPPED_DATA))
def test_load_mapped_data_returns_saved_value(mapped_file, ids_path):
    """load_mapped_data returns each value as saved, type included."""
    result = load_mapped_data([ids_path], REFERENCE_SHOT, mapped_file)

    assert list(result) == [ids_path]
    assert_mapped_value_equal(result[ids_path], MAPPED_DATA[ids_path])


def test_mapped_file_holds_no_pickle(mapped_file):
    """Every array in the file loads without pickle, so the file can be read anywhere."""
    with np.load(mapped_file, allow_pickle=False) as npz:
        for name in npz.files:
            assert not npz[name].dtype.hasobject, name


@pytest.mark.parametrize("value", [
    np.array([1.0, "a"], dtype=object),
    [1.0, 2.0],
    None,
])
def test_save_mapped_data_unsupported_value_raises(tmp_path, value):
    """Values the format cannot store without pickle are refused, naming the path."""
    with pytest.raises(TypeError, match="equilibrium.time"):
        save_mapped_data({'equilibrium.time': value}, REFERENCE_SHOT, tmp_path / "mapped.npz")


def test_load_mapped_data_returns_requested_paths_only(mapped_file):
    """Only the requested paths are returned, in the requested order."""
    ids_paths = ['equilibrium.time', 'ece.channel.t_e.data']

    assert list(load_mapped_data(ids_paths, REFERENCE_SHOT, mapped_file)) == ids_paths


def test_load_mapped_data_other_shot_raises(mapped_file):
    """A file saved for another shot is refused."""
    with pytest.raises(ValueError, match=str(REFERENCE_SHOT)):
        load_mapped_data(['equilibrium.time'], REFERENCE_SHOT + 1, mapped_file)


# Per option, ImasComposer arguments that set it to a non-default value; a run id needs its tree
OTHER_OPTIONS = {
    'efit_tree': {'efit_tree': "EFIT02"},
    'efit_run_id': {'efit_tree': "EFIT", 'efit_run_id': "01"},
    'profiles_tree': {'profiles_tree': "OMFIT_PROFS"},
    'profiles_run_id': {'profiles_tree': "OMFIT_PROFS", 'profiles_run_id': "01"},
    'fast_ece': {'fast_ece': True},
    'include_rip': {'include_rip': True},
    'crop_core_profiles': {'crop_core_profiles': True},
}


def test_composer_options_cover_imas_composer_arguments():
    """Every ImasComposer argument is stored with the data, so none can be mismatched unseen."""
    arguments = list(inspect.signature(ImasComposer.__init__).parameters)[1:]

    assert list(COMPOSER_OPTIONS) == arguments
    assert set(OTHER_OPTIONS) == set(arguments)


@pytest.mark.parametrize("option, arguments", OTHER_OPTIONS.items())
def test_load_mapped_data_other_options_raises(mapped_file, option, arguments):
    """A file saved with the default composer is refused for a composer with another option."""
    with pytest.raises(ValueError, match=option):
        load_mapped_data(['equilibrium.time'], REFERENCE_SHOT, mapped_file,
                         composer=ImasComposer(**arguments))


@pytest.mark.parametrize("option, arguments", OTHER_OPTIONS.items())
def test_load_mapped_data_same_options(tmp_path, option, arguments):
    """A file saved with a non-default composer loads for a composer with the same options,
    and is refused for the default one."""
    path = tmp_path / "mapped.npz"
    save_mapped_data(MAPPED_DATA, REFERENCE_SHOT, path, composer=ImasComposer(**arguments))

    result = load_mapped_data(['equilibrium.time'], REFERENCE_SHOT, path,
                              composer=ImasComposer(**arguments))

    np.testing.assert_array_equal(result['equilibrium.time'], MAPPED_DATA['equilibrium.time'])
    with pytest.raises(ValueError, match=option):
        load_mapped_data(['equilibrium.time'], REFERENCE_SHOT, path)


def test_load_mapped_data_missing_path_raises(mapped_file):
    """A path the file holds no data for raises and names the path."""
    with pytest.raises(KeyError, match="equilibrium.time_slice.global_quantities.ip"):
        load_mapped_data(['equilibrium.time', 'equilibrium.time_slice.global_quantities.ip'],
                         REFERENCE_SHOT, mapped_file)


def test_simple_load_output_round_trip(tmp_path, recorded_fetch):
    """What simple_load composes loads back unchanged."""
    fetched = simple_load(TF_PATHS, REFERENCE_SHOT)
    path = tmp_path / "tf.npz"

    save_mapped_data(fetched, REFERENCE_SHOT, path)
    result = load_mapped_data(TF_PATHS, REFERENCE_SHOT, path)

    for ids_path in TF_PATHS:
        assert_mapped_value_equal(result[ids_path], fetched[ids_path])


@pytest.mark.integration
@pytest.mark.requires_mdsplus
@pytest.mark.requires_toksearch
@requires_toksearch
class TestAgainstRealData:
    """Tests that fetch real DIII-D data through toksearch."""

    def test_ptdata_requirement_shape(self):
        """A __ptdata__ requirement returns the data/times/rarray dict."""
        req = Requirement("BT", REFERENCE_SHOT, "__ptdata__")

        value = fetch_requirements([req])[req.as_key()]

        assert not isinstance(value, Exception), value
        assert set(value) == {'data', 'times', 'rarray'}
        assert len(value['data']) > 1
        assert len(value['times']) == len(value['data'])
        assert len(value['rarray']) > 4

    def test_bad_pointname_returns_no_data(self):
        """A nonexistent pointname is not an error in ptdata2() TDI: ptdata
        signals it through an all-zero pthead2 header.  fetch_requirements
        stores it as NoData.
        """
        req = Requirement("NOSUCHPOINT", REFERENCE_SHOT, "__ptdata__")

        value = fetch_requirements([req])[req.as_key()]

        assert isinstance(value, NoData), value

    def test_tree_requirement(self):
        """A named-tree requirement returns an array."""
        composer = ImasComposer()
        paths = composer.get_supported_fields('equilibrium')
        _, requirements = composer.resolve(paths, REFERENCE_SHOT, {})
        tree_reqs = [r for r in requirements if r.treename not in (None, "__ptdata__")]
        assert tree_reqs, "expected at least one named-tree requirement"

        req = tree_reqs[0]
        value = fetch_requirements([req])[req.as_key()]

        assert not isinstance(value, Exception), value
        assert np.asarray(value).size > 0

    @pytest.mark.parametrize("mds_path, shot, treename", [
        ("\\EFIT01::TOP.RESULTS.GEQDSK.GTIME", REFERENCE_SHOT, "EFIT01"),
        ("\\EFIT01::TOP.RESULTS.GEQDSK.SSIMAG", REFERENCE_SHOT, "EFIT01"),
        (".ECH.SYSTEM_1.GYROTRON.FREQUENCY", 203321, "RF"),  # numpy scalar
    ])
    def test_tree_floats_cast_to_float64(self, mds_path, shot, treename):
        """MDSplus stores these nodes as float32; fetch_requirements hands them over
        as float64 with unchanged values."""
        req = Requirement(mds_path, shot, treename)

        value = fetch_requirements([req])[req.as_key()]
        raw = fetch_many_from_req([req])[req.as_key()]

        assert raw.dtype == np.float32
        assert value.dtype == np.float64
        np.testing.assert_array_equal(value, raw)

    @pytest.mark.parametrize("mds_path, expected_type", [
        (".ECH.NUM_SYSTEMS", np.int16),
        (".ECH.SYSTEM_1.GYROTRON.NAME", str),
    ])
    def test_tree_non_floats_unchanged(self, mds_path, expected_type):
        """Integer and string nodes are handed over as fetched."""
        req = Requirement(mds_path, 203321, "RF")

        value = fetch_requirements([req])[req.as_key()]
        raw = fetch_many_from_req([req])[req.as_key()]

        assert type(value) is expected_type
        assert value == raw

    def test_ptdata_floats_cast_to_float64(self):
        """ptdata 'data' and 'times' are handed over as float64 with unchanged values."""
        req = Requirement("BT", REFERENCE_SHOT, "__ptdata__")

        value = fetch_requirements([req])[req.as_key()]
        raw = fetch_many_from_req([req])[req.as_key()]

        for field in ('data', 'times'):
            assert value[field].dtype == np.float64
            np.testing.assert_array_equal(value[field], raw[field])

    @pytest.mark.parametrize("pointname", ["BT", "IP", "IPSPR15V", "DIAMAG3"])
    def test_ptdata_times_are_milliseconds(self, pointname):
        """Compose functions divide 'times' by 1000, so the fetcher must return ms."""
        req = Requirement(pointname, REFERENCE_SHOT, "__ptdata__")

        value = fetch_requirements([req])[req.as_key()]

        assert not isinstance(value, Exception), value
        times = np.asarray(value['times'])
        # DIII-D shots run for a few seconds; in ms that is O(1e3), not O(1)
        assert times[-1] > 100.0, f"{pointname}: times look like seconds, not ms"

    def test_simple_load_end_to_end(self):
        """simple_load resolves, fetches and composes through the toksearch backend."""
        paths = TF_PATHS

        result = simple_load(paths, REFERENCE_SHOT)

        assert set(result) == set(paths)
        data = np.asarray(result['tf.b_field_tor_vacuum_r.data'])
        time = np.asarray(result['tf.b_field_tor_vacuum_r.time'])
        assert data.size > 1
        assert time.size == data.size
        # time is converted to seconds during compose
        assert time[-1] < 100.0

    @pytest.mark.parametrize("ids_name", ["tf", "ec_launchers"])
    def test_mapped_data_round_trip(self, tmp_path, ids_name):
        """Every field simple_load composes for an IDS loads back unchanged, type included."""
        ids_paths = ImasComposer().get_supported_fields(ids_name)
        mapped = simple_load(ids_paths, 203321)
        path = tmp_path / f"{ids_name}.npz"

        save_mapped_data(mapped, 203321, path)
        result = load_mapped_data(ids_paths, 203321, path)

        for ids_path in ids_paths:
            assert_mapped_value_equal(result[ids_path], mapped[ids_path])
