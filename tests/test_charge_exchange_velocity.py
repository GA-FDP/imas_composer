"""
Tests for the CER toroidal rotation, channel.ion.velocity_tor.

OMAS cannot serve as the reference, since it writes ROTC of the tangential and ROT of the vertical
channels into velocity_tor. The offline tests feed a synthetic tree through the resolve-compose loop,
with expected values written out by hand. The tests marked requires_mdsplus check the units and the
meaning of ROT_ERR against the tree.
"""
import awkward as ak
import numpy as np
import pytest

from imas_composer import ImasComposer, NoData
from imas_composer.core import Requirement
from imas_composer.fetchers import fetch_requirements
from tests.conftest import TEST_SHOTS, resolve_and_compose

SHOT = 200000
CHANNEL = 'charge_exchange.channel'
TOR = f'{CHANNEL}.ion.velocity_tor'


# -----------------------------------------------------------------------------
# Synthetic tree
# -----------------------------------------------------------------------------

def _node(sub, ch, node):
    return f'\\IONS::TOP.CER.CERAUTO.{sub}.CHANNEL{ch:02d}.{node}'


def _channel(times=(1000.0, 1005.0), **nodes):
    """One active channel: signal nodes in tree units; an absent node has no data."""
    return {'times': times, 'nodes': nodes}


def _tree(channels):
    """MDSplus-shaped data keyed by path; channels maps (subsystem, 1-based channel) to _channel(...)."""
    data = {}
    for sub in ('TANGENTIAL', 'VERTICAL'):
        lengths = np.zeros(56, dtype=int)
        lengths[[ch - 1 for s, ch in channels if s == sub]] = 1000
        data[f'getnci("CER.CERAUTO.{sub}.CHANNEL*:TIME","LENGTH")'] = lengths
    for (sub, ch), spec in channels.items():
        for node, value in spec['nodes'].items():
            data[_node(sub, ch, node)] = np.asarray(value, dtype=np.float32)
            data[f'dim_of({_node(sub, ch, node)}, 0)'] = np.asarray(spec['times'], dtype=np.float32)
    return data


def _load(ids_paths, channels):
    """Resolve and compose ids_paths from the synthetic tree; also return every requested MDSplus path."""
    composer, tree, raw_data = ImasComposer(), _tree(channels), {}
    for _ in range(10):
        status, requirements = composer.resolve(ids_paths, SHOT, raw_data)
        if all(status.values()):
            break
        for req in requirements:
            raw_data[req.as_key()] = tree.get(req.mds_path, NoData(f'no data: {req.mds_path}'))
    assert all(status.values())
    return composer.compose(ids_paths, SHOT, raw_data), {key[0] for key in raw_data}


@pytest.fixture
def mixed_channels():
    """Tangential chords with and without ROTC, vertical chords with and without ROT."""
    errors = {'ROT_ERR': [5.0, 13.0], 'ROT_ERR_PS': [3.0, 5.0]}
    return {
        ('TANGENTIAL', 1): _channel(ROT=[50.0, -60.0], ROTC=[70.0, -80.0], **errors),
        ('TANGENTIAL', 25): _channel(ROT=[10.0, 20.0], **errors),
        ('VERTICAL', 17): _channel(),
        ('VERTICAL', 18): _channel(ROT=[-3.0, 4.0], **errors),
    }


# -----------------------------------------------------------------------------
# Toroidal velocity
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('ids_path,expected', [
    (f'{TOR}.data', [[[7e4, -8e4]], [[]], [[]], [[]]]),
    (f'{TOR}.error', [[[[3e3, 5e3], [4e3, 12e3]]], [[[], []]], [[[], []]], [[[], []]]]),
    (f'{TOR}.data_error_upper', [[[5e3, 13e3]], [[]], [[]], [[]]]),
    (f'{TOR}.time', [[[1.0, 1.005]], [[]], [[]], [[]]]),
])
def test_velocity_tor_per_channel(mixed_channels, ids_path, expected):
    """Only chords with ROTC have values and errors; the others stay in place and empty."""
    composed, _ = _load([ids_path, f'{CHANNEL}.identifier'], mixed_channels)
    assert list(composed[f'{CHANNEL}.identifier']) == ['T01', 'T25', 'V17', 'V18']
    assert ak.to_list(composed[ids_path]) == expected


def test_time_is_converted_in_float64():
    """The tree stores float32 ms; dividing in float32 would round 4321.7 ms by up to 2.4e-7 s."""
    times = np.array([1000.1, 4321.7], dtype=np.float32)
    composed, _ = _load([f'{TOR}.time'], {('TANGENTIAL', 1): _channel(times=times, ROTC=[1.0, 2.0])})
    time = ak.to_numpy(ak.flatten(composed[f'{TOR}.time'], axis=None))
    assert time.dtype == np.float64
    np.testing.assert_array_equal(time, times.astype(np.float64) / 1000.0)


# -----------------------------------------------------------------------------
# Uncertainty
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('total,statistical,error,error_upper', [
    (5.0, 3.0, [3e3, 4e3], 5e3),             # 3-4-5
    (13.0, 5.0, [5e3, 12e3], 13e3),          # 5-12-13
    (2.0, 2.0, [2e3, 0.0], 2e3),             # no systematic part is valid
    (2.0, 0.0, [np.inf, 2e3], 2e3),
    (2.0, -1.0, [np.inf, 2e3], 2e3),
    (0.0, 1.0, [1e3, np.inf], np.inf),
    (-1.0, 1.0, [1e3, np.inf], np.inf),
])
def test_error_split(total, statistical, error, error_upper):
    """ROT_ERR is the total: the systematic part is what the statistical one leaves in quadrature."""
    channels = {('TANGENTIAL', 1): _channel(times=[1000.0], ROTC=[9.0], ROT_ERR=[total], ROT_ERR_PS=[statistical])}
    composed, _ = _load([f'{TOR}.error', f'{TOR}.data_error_upper'], channels)
    np.testing.assert_allclose(ak.to_numpy(composed[f'{TOR}.error'])[0, 0, :, 0], error, rtol=1e-12)
    assert composed[f'{TOR}.data_error_upper'][0, 0, 0] == error_upper


@pytest.mark.parametrize('n_times', [1, 2])
def test_older_shot_without_statistical_error(n_times):
    """Without ROT_ERR_PS the total cannot be split: error is NoData, while data_error_upper is still served."""
    channels = {('TANGENTIAL', 1): _channel(times=[1000.0] * n_times, ROTC=[9.0] * n_times, ROT_ERR=[2.0] * n_times)}
    composed, _ = _load([f'{TOR}.error', f'{TOR}.data_error_upper'], channels)
    assert isinstance(composed[f'{TOR}.error'], NoData)
    assert ak.to_list(composed[f'{TOR}.data_error_upper']) == [[[2e3] * n_times]]


def test_total_below_statistical_error_raises():
    channels = {('TANGENTIAL', 7): _channel(times=[1000.0], ROTC=[9.0], ROT_ERR=[1.0], ROT_ERR_PS=[2.0])}
    with pytest.raises(ValueError, match='TANGENTIAL channel 07: ROT_ERR_PS is missing or larger'):
        _load([f'{TOR}.error'], channels)


@pytest.mark.parametrize('field', ['error', 'data_error_upper'])
def test_error_of_another_length_raises(field):
    """An error must not be attributed to the wrong sample."""
    channels = {('TANGENTIAL', 7): _channel(ROTC=[9.0, 8.0], ROT_ERR=[2.0] * 3, ROT_ERR_PS=[1.0] * 3)}
    with pytest.raises(ValueError, match='TANGENTIAL channel 07: 2 ROTC but 3 ROT_ERR samples'):
        _load([f'{TOR}.{field}'], channels)


# -----------------------------------------------------------------------------
# Requirement isolation
# -----------------------------------------------------------------------------

ALL_CHANNELS = [('TANGENTIAL', 1), ('TANGENTIAL', 25), ('VERTICAL', 17), ('VERTICAL', 18)]


@pytest.mark.parametrize('ids_path,path_fn,nodes,channels', [
    (f'{TOR}.data', _node, ['ROTC'], ALL_CHANNELS[:2]),
    (f'{TOR}.error', _node, ['ROTC', 'ROT_ERR', 'ROT_ERR_PS'], ALL_CHANNELS[:2]),
    (f'{TOR}.data_error_upper', _node, ['ROTC', 'ROT_ERR'], ALL_CHANNELS[:2]),
    (f'{TOR}.time', lambda *node: f'dim_of({_node(*node)}, 0)', ['ROTC'], ALL_CHANNELS[:2]),
])
def test_field_requests_only_its_own_nodes(mixed_channels, ids_path, path_fn, nodes, channels):
    """The errors need ROTC to know which chords have a value."""
    _, requested = _load([ids_path], mixed_channels)
    assert {path for path in requested if not path.startswith('getnci')} == {
        path_fn(sub, ch, node) for sub, ch in channels for node in nodes}


# -----------------------------------------------------------------------------
# Against the tree
# -----------------------------------------------------------------------------

@pytest.fixture(scope='module', params=TEST_SHOTS)
def shot(request):
    return request.param


@pytest.fixture(scope='module')
def composed_shot(shot):
    return resolve_and_compose(ImasComposer(), [f'{TOR}.data', f'{TOR}.error', f'{TOR}.data_error_upper',
                                                f'{TOR}.time'], shot)


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_tree_units(shot):
    expected = {_node('TANGENTIAL', 1, node): 'km/s' for node in ('ROTC', 'ROT_ERR', 'ROT_ERR_PS')}
    requirements = {path: Requirement(f'units_of({path})', shot, 'IONS') for path in expected}
    raw_data = fetch_requirements(list(requirements.values()))
    # some units are stored with a trailing null character
    assert {path: raw_data[req.as_key()].strip('\0 ') for path, req in requirements.items()} == expected


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_error_components_add_up_to_the_total(composed_shot):
    """Every value has an error, none is masked, and no sample has ROT_ERR below ROT_ERR_PS, which would raise."""
    data, error, total = (composed_shot[f'{TOR}.{x}'] for x in ('data', 'error', 'data_error_upper'))
    n_samples = ak.to_list(ak.num(data, axis=-1))
    assert ak.sum(n_samples) > 0
    assert ak.to_list(ak.num(total, axis=-1)) == n_samples
    assert ak.to_list(ak.num(error[..., 0, :], axis=-1)) == n_samples
    assert ak.to_list(ak.num(composed_shot[f'{TOR}.time'], axis=-1)) == n_samples
    assert np.all(np.isfinite(ak.to_numpy(ak.flatten(error, axis=None))))
    np.testing.assert_allclose(np.sqrt(ak.to_numpy(ak.flatten(ak.sum(error**2, axis=-2), axis=None))),
                               ak.to_numpy(ak.flatten(total, axis=None)))
