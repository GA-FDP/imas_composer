"""
Offline tests for the MSE mapping (imas_composer.ids.mse).

They check that every field requests only the EFIT02ER MEASUREMENTS nodes it needs, and that
compose converts them to the IMAS mse IDS: angles in rad, times in s, channel-first arrays, the
coefficients in the order of the IMAS DD. They need no MDSplus: the raw data is synthetic and the
expected values are worked out by hand.
"""
import numpy as np
import pytest

from imas_composer import ImasComposer
from imas_composer.core import Requirement
from imas_composer.ids.mse import MseMapper

MSE_SHOT = 200000
TREE = 'EFIT02ER'
MEAS = '\\EFIT02ER::TOP.MEASUREMENTS'

# Field -> MEASUREMENTS nodes it needs
FIELD_NODES = {
    'mse.channel.polarisation_angle.time': {'TANGAM', 'MTIME'},
    'mse.channel.polarisation_angle.data': {'TANGAM'},
    'mse.channel.polarisation_angle.data_error_upper': {'TANGAM', 'SIGGAM'},
    'mse.channel.polarisation_angle.validity_timed': {'FWTGAM'},
    'mse.channel.active_spatial_resolution.time': {'RRGAM', 'MTIME'},
    'mse.channel.active_spatial_resolution.centre.r': {'RRGAM'},
    'mse.channel.active_spatial_resolution.centre.z': {'ZZGAM'},
    'mse.channel.active_spatial_resolution.geometric_coefficients': {
        'A1GAM', 'A2GAM', 'A3GAM', 'A4GAM', 'A5GAM', 'A6GAM'},
}

# Two slices (rows) of three channels (columns), as EFIT stores them
MTIME = np.array([100.0, 200.0])  # ms
TANGAM = np.array([[0.0, 1.0, -1.0], [np.sqrt(3), 0.0, 1.0]])
SIGGAM = np.full((2, 3), 0.02)
# 0: not fitted; 1e11: fill value above MAX_VALID_WEIGHT
FWTGAM = np.array([[50.0, 0.0, 50.0], [1e11, 50.0, 50.0]])
CHANNEL_R = np.array([1.7, 1.9, 2.1])
CHANNEL_Z = np.array([0.0, 0.05, -0.05])
# A1..A6 of channel c are (k + 1) * 10 ** c, so every coefficient of every channel is distinct
COEFFICIENTS = {f'A{k + 1}GAM': (k + 1) * 10.0 ** np.arange(3) for k in range(6)}
# The same in the order of the IMAS DD, (n_channels, 9): numerator B_Z, B_R, B_phi, E_R; denominator
# B_Z, B_R, B_phi, E_R, E_Z (Rice 1999, eq. 2)
IMAS_COEFFICIENTS = np.array([[1, 0, 0, 5, 4, 3, 2, np.nan, 6]]) * 10.0 ** np.arange(3)[:, None]
# netCDF fill value EFIT writes into every MEASUREMENTS node of a slice it did not write
FILL = 9.96920997e36


def static(row: np.ndarray) -> np.ndarray:
    return np.broadcast_to(row, (2, row.size)).copy()


RAW_NODES = {
    'MTIME': MTIME, 'TANGAM': TANGAM, 'SIGGAM': SIGGAM, 'FWTGAM': FWTGAM,
    'RRGAM': static(CHANNEL_R), 'ZZGAM': static(CHANNEL_Z),
    **{node: static(values) for node, values in COEFFICIENTS.items()},
}


def with_unwritten_slice(nodes: dict = RAW_NODES) -> dict:
    """The nodes with a third slice at 300 ms that EFIT did not write: the fill value everywhere."""
    filled = {node: np.vstack([values, np.full((1, values.shape[1]), FILL)])
              for node, values in nodes.items() if node != 'MTIME'}
    return {'MTIME': np.append(nodes['MTIME'], 300.0), **filled}


def raw_data(nodes: dict = RAW_NODES) -> dict:
    return {Requirement(f'{MEAS}.{node}', MSE_SHOT, TREE).as_key(): value
            for node, value in nodes.items()}


@pytest.fixture(scope='module')
def composer():
    return ImasComposer()


def compose(composer, path, nodes=RAW_NODES):
    return composer.compose([path], MSE_SHOT, raw_data(nodes))[path]


def test_supported_fields_are_exactly_the_mapped_ones(composer):
    assert set(composer.get_supported_fields('mse')) == set(FIELD_NODES)


@pytest.mark.parametrize('path, nodes', FIELD_NODES.items(), ids=list(FIELD_NODES))
def test_field_requests_only_its_nodes(composer, path, nodes):
    status, reqs = composer.resolve([path], MSE_SHOT, {})

    assert status == {path: False}
    assert set(reqs) == {Requirement(f'{MEAS}.{node}', MSE_SHOT, TREE) for node in nodes}


def test_all_fields_load_in_one_round(composer):
    paths = list(FIELD_NODES)
    status, reqs = composer.resolve(paths, MSE_SHOT, {})
    assert {r.mds_path for r in reqs} == {f'{MEAS}.{node}' for node in MseMapper.NODES}

    raw = raw_data()
    status, reqs = composer.resolve(paths, MSE_SHOT, raw)
    assert all(status.values()) and reqs == []
    assert set(composer.compose(paths, MSE_SHOT, raw)) == set(paths)


def test_polarisation_angle_is_arctan_of_tangam_channel_first(composer):
    expected = np.array([[0.0, np.pi / 3], [np.pi / 4, 0.0], [-np.pi / 4, np.pi / 4]])
    np.testing.assert_allclose(compose(composer, 'mse.channel.polarisation_angle.data'), expected,
                               atol=1e-15)


def test_angle_error_is_tangent_error_times_dgamma_dtan(composer):
    # dgamma/dtan = 1 / (1 + tan^2): 1 at tan 0, 1/2 at tan 1, 1/4 at tan sqrt(3)
    expected = 0.02 * np.array([[1.0, 0.25], [0.5, 1.0], [0.5, 0.5]])
    np.testing.assert_allclose(
        compose(composer, 'mse.channel.polarisation_angle.data_error_upper'), expected, rtol=1e-14)


def test_validity_marks_samples_efit_did_not_fit(composer):
    expected = np.array([[0, -2], [-2, 0], [0, 0]])
    np.testing.assert_array_equal(
        compose(composer, 'mse.channel.polarisation_angle.validity_timed'), expected)


def test_time_is_mtime_in_seconds_for_every_channel(composer):
    np.testing.assert_allclose(compose(composer, 'mse.channel.polarisation_angle.time'),
                               [[0.1, 0.2]] * 3)


@pytest.mark.parametrize('path, expected', [
    ('mse.channel.active_spatial_resolution.time', [[0.1]] * 3),
    ('mse.channel.active_spatial_resolution.centre.r', CHANNEL_R[:, None]),
    ('mse.channel.active_spatial_resolution.centre.z', CHANNEL_Z[:, None]),
])
def test_geometry_is_one_entry_per_channel(composer, path, expected):
    np.testing.assert_allclose(compose(composer, path), expected)


def test_coefficients_follow_the_imas_order(composer):
    coefficients = compose(composer, 'mse.channel.active_spatial_resolution.geometric_coefficients')

    assert coefficients.shape == (3, 1, 9)
    np.testing.assert_array_equal(coefficients[:, 0, :], IMAS_COEFFICIENTS)


@pytest.mark.parametrize('path, expected', [
    ('mse.channel.active_spatial_resolution.time', [[0.1]] * 3),
    ('mse.channel.active_spatial_resolution.centre.r', CHANNEL_R[:, None]),
    ('mse.channel.active_spatial_resolution.centre.z', CHANNEL_Z[:, None]),
    ('mse.channel.active_spatial_resolution.geometric_coefficients', IMAS_COEFFICIENTS[:, None, :]),
])
def test_geometry_skips_a_slice_efit_did_not_write(composer, path, expected):
    np.testing.assert_array_equal(compose(composer, path, with_unwritten_slice()), expected)


@pytest.mark.parametrize('path, unwritten', [
    ('mse.channel.polarisation_angle.data', np.nan),
    ('mse.channel.polarisation_angle.data_error_upper', np.nan),
    ('mse.channel.polarisation_angle.validity_timed', -2),
])
def test_a_slice_efit_did_not_write_is_masked(composer, path, unwritten):
    """arctan(fill) would be pi / 2 with an uncertainty of 1e-38: it must not look like a measurement."""
    values = compose(composer, path, with_unwritten_slice())

    assert values.shape == (3, 3)
    np.testing.assert_array_equal(values[:, 2], [unwritten] * 3)
    np.testing.assert_array_equal(values[:, :2], compose(composer, path))


def test_a_channel_without_geometry_on_every_slice_is_nan(composer):
    nodes = dict(RAW_NODES)
    nodes['ZZGAM'] = RAW_NODES['ZZGAM'].copy()
    nodes['ZZGAM'][:, 1] = FILL

    centre_z = compose(composer, 'mse.channel.active_spatial_resolution.centre.z', nodes)

    np.testing.assert_array_equal(centre_z[:, 0], [0.0, np.nan, -0.05])


def test_geometry_without_any_written_slice_raises(composer):
    nodes = dict(RAW_NODES)
    nodes['RRGAM'] = np.full_like(RAW_NODES['RRGAM'], FILL)
    with pytest.raises(ValueError, match='fill value on every slice'):
        compose(composer, 'mse.channel.active_spatial_resolution.centre.r', nodes)


@pytest.mark.parametrize('node, path', [
    ('RRGAM', 'mse.channel.active_spatial_resolution.centre.r'),
    ('ZZGAM', 'mse.channel.active_spatial_resolution.centre.z'),
    ('A1GAM', 'mse.channel.active_spatial_resolution.geometric_coefficients'),
])
def test_time_dependent_geometry_raises(composer, node, path):
    nodes = dict(RAW_NODES)
    nodes[node] = RAW_NODES[node] * np.array([[1.0], [1.01]])
    with pytest.raises(ValueError, match='not the same on every slice'):
        compose(composer, path, nodes)
