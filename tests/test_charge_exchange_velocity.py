"""
Tests for the CER rotation and the line of sight it belongs to: channel.ion.velocity_tor, the line shift
channel.spectrum.processed_line.{shift, wavelength_central} and channel.aperture.centre.

OMAS cannot serve as the reference, since it writes ROTC of the tangential and ROT of the vertical
channels into velocity_tor. The offline tests feed a synthetic tree through the resolve-compose loop,
with expected values written out by hand. The tests marked requires_mdsplus check the units, the
meaning of ROT and ROT_ERR and the sign convention against the tree.
"""
import awkward as ak
import numpy as np
import pytest
from scipy.constants import speed_of_light

from imas_composer import ImasComposer, NoData
from imas_composer.core import Requirement
from imas_composer.fetchers import fetch_requirements
from tests.conftest import TEST_SHOTS, resolve_and_compose

SHOT = 200000
CHANNEL = 'charge_exchange.channel'
TOR = f'{CHANNEL}.ion.velocity_tor'
SHIFT = f'{CHANNEL}.spectrum.processed_line.shift'
APERTURE = f'{CHANNEL}.aperture.centre'
WAVELENGTH = f'{CHANNEL}.spectrum.processed_line.wavelength_central'
POSITION = f'{CHANNEL}.position'
GEOMETRY_PATHS = [f'{APERTURE}.r', f'{APERTURE}.z', f'{APERTURE}.phi',
                  f'{POSITION}.r.data', f'{POSITION}.z.data', f'{POSITION}.phi.data']


# -----------------------------------------------------------------------------
# Synthetic tree
# -----------------------------------------------------------------------------

def _node(sub, ch, node):
    return f'\\IONS::TOP.CER.CERAUTO.{sub}.CHANNEL{ch:02d}.{node}'


def _leaf(sub, ch, leaf):
    return f'\\IONS::TOP.CER.CALIBRATION.{sub}.CHANNEL{ch:02d}:{leaf}'


def _channel(times=(1000.0, 1005.0), leaves=None, **nodes):
    """One active channel: signal nodes in tree units and CALIBRATION leaves; an absent node has no data.

    The wavelength is chosen such that 1 km/s is a shift of 1 pm.
    """
    calibration = {'LENS_R': 2.5, 'LENS_Z': 0.1, 'LENS_PHI': 90.0, 'WAVELENGTH': 2997.92458}
    return {'times': times, 'nodes': nodes, 'leaves': calibration if leaves is None else leaves}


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
        for leaf, value in spec['leaves'].items():
            data[_leaf(sub, ch, leaf)] = np.float32(value)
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


@pytest.mark.parametrize('path,node', [(f'{SHIFT}.time', 'ROT'), (f'{TOR}.time', 'ROTC')])
def test_time_is_converted_in_float64(path, node):
    """The tree stores float32 ms; dividing in float32 would round 4321.7 ms by up to 2.4e-7 s."""
    times = np.array([1000.1, 4321.7], dtype=np.float32)
    composed, _ = _load([path], {('TANGENTIAL', 1): _channel(times=times, **{node: [1.0, 2.0]})})
    time = ak.to_numpy(ak.flatten(composed[path], axis=None))
    assert time.dtype == np.float64
    np.testing.assert_array_equal(time, times.astype(np.float64) / 1000.0)


# -----------------------------------------------------------------------------
# Line shift
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('field,expected', [
    ('data', [[[[5e-11, -6e-11]]], [[[1e-11, 2e-11]]], [[[]]], [[[-3e-12, 4e-12]]]]),
    ('data_error_upper', [[[[5e-12, 13e-12]]], [[[5e-12, 13e-12]]], [[[]]], [[[5e-12, 13e-12]]]]),
    ('time', [[[[1.0, 1.005]]], [[[1.0, 1.005]]], [[[]]], [[[1.0, 1.005]]]]),
])
def test_shift_per_channel(mixed_channels, field, expected):
    """ROT is served on every chord that has it, with or without ROTC; the others stay in place and empty."""
    composed, _ = _load([f'{SHIFT}.{field}'], mixed_channels)
    composed, expected = composed[f'{SHIFT}.{field}'], ak.Array(expected)
    assert composed.ndim == expected.ndim
    assert ak.to_list(ak.num(composed, axis=-1)) == ak.to_list(ak.num(expected, axis=-1))
    np.testing.assert_allclose(ak.flatten(composed, axis=None), ak.flatten(expected, axis=None), rtol=1e-7)


def test_shift_uses_the_wavelength_of_each_channel():
    """100 km/s shifts C VI 8-7 by 1.764721 A and B V 7-6 by 1.649474 A."""
    leaves = [{'WAVELENGTH': 5290.5}, {'WAVELENGTH': 4945.0}]
    channels = {('TANGENTIAL', ch): _channel(times=[1000.0], leaves=leaf, ROT=[100.0])
                for ch, leaf in zip((1, 25), leaves)}
    composed, _ = _load([f'{SHIFT}.data', WAVELENGTH], channels)
    np.testing.assert_allclose(ak.to_numpy(composed[f'{SHIFT}.data'])[:, 0, 0, 0], [1.764721e-10, 1.649474e-10],
                               rtol=1e-6)
    np.testing.assert_allclose(composed[WAVELENGTH], [[[5290.5e-10]], [[4945.0e-10]]], rtol=1e-12)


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


def test_shift_error_is_the_scaled_rotation_error(mixed_channels):
    """The split itself is the one of velocity_tor.error; the shift has it on every chord with ROT."""
    composed, _ = _load([f'{SHIFT}.error'], mixed_channels)
    error = composed[f'{SHIFT}.error']
    for i in (0, 1, 3):
        np.testing.assert_allclose(ak.to_numpy(error[i])[0, 0], [[3e-12, 5e-12], [4e-12, 12e-12]], rtol=1e-7)
    assert ak.to_list(error[2]) == [[[[], []]]]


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
# Line of sight
# -----------------------------------------------------------------------------

def test_aperture_units():
    leaves = {'LENS_R': 2.5, 'LENS_Z': -0.25, 'LENS_PHI': 90.0}
    composed, _ = _load([f'{APERTURE}.r', f'{APERTURE}.z', f'{APERTURE}.phi'],
                        {('TANGENTIAL', 1): _channel(leaves=leaves)})
    assert composed[f'{APERTURE}.r'].tolist() == [2.5]
    assert composed[f'{APERTURE}.z'].tolist() == [-0.25]
    np.testing.assert_allclose(composed[f'{APERTURE}.phi'], [-np.pi / 2], rtol=1e-12)


def _cylindrical(point):
    """(R, Z, angle in degrees) as the tree stores a Cartesian point; its angles are clockwise from above."""
    x, y, z = point
    return np.hypot(x, y), z, -np.degrees(np.arctan2(y, x))


def _served_velocity(composed, channel):
    """Velocity along the line of sight that the served shift of a channel stands for, in m/s."""
    return ak.to_numpy(composed[f'{SHIFT}.data'][channel, 0, 0]) / composed[WAVELENGTH][channel, 0, 0] * speed_of_light


def _served_sightlines(composed):
    """Unit vectors (R, phi, Z) from aperture.centre to position, one array of samples per channel."""
    result = []
    for i in range(len(composed[f'{APERTURE}.r'])):
        r, z, phi = (ak.to_numpy(composed[f'{POSITION}.{c}.data'][i]) for c in ('r', 'z', 'phi'))
        lens_r, lens_z, lens_phi = (composed[f'{APERTURE}.{c}'][i] for c in ('r', 'z', 'phi'))
        w = np.stack([r - lens_r * np.cos(lens_phi - phi), -lens_r * np.sin(lens_phi - phi), z - lens_z])
        result.append(w / np.linalg.norm(w, axis=0))
    return result


@pytest.mark.parametrize('sub,lens,measurement,w_phi_sign', [
    ('TANGENTIAL', (2.4, -1.0, 0.1), (1.8, 0.4, 0.0), 1),     # looks along +phi, counter-clockwise from above
    ('TANGENTIAL', (2.4, 1.0, 0.1), (1.8, -0.4, 0.0), -1),
    ('TANGENTIAL', (-1.0, 2.4, 0.0), (-1.4, -1.2, 0.05), 1),
    ('VERTICAL', (0.3, 2.0, 1.5), (0.0, 1.9, 0.0), 1),
])
def test_served_geometry_projects_a_toroidal_flow(sub, lens, measurement, w_phi_sign):
    """The line of sight rebuilt from the served fields is the one the tree values were made from.

    The sightline and the flow are set up in Cartesian coordinates, so a wrong angle sign or a
    swapped direction in the mapper cannot cancel out.
    """
    lens, measurement = np.array(lens), np.array(measurement)
    w = (measurement - lens) / np.linalg.norm(measurement - lens)
    omega = 3.0e4                                                        # rad/s, counter-clockwise from above
    flow = np.cross([0.0, 0.0, omega], measurement)
    lens_r, lens_z, lens_phi = _cylindrical(lens)
    r, z, view_phi = _cylindrical(measurement)
    channels = {(sub, 1): _channel(
        times=[1000.0], leaves={'LENS_R': lens_r, 'LENS_Z': lens_z, 'LENS_PHI': lens_phi, 'WAVELENGTH': 5290.5},
        ROT=[flow @ w / 1000.0], R=[r], Z=[z], VIEW_PHI=[view_phi])}

    composed, _ = _load([*GEOMETRY_PATHS, f'{SHIFT}.data', WAVELENGTH], channels)

    e_r = np.array([measurement[0], measurement[1], 0.0]) / r
    e_phi = np.array([-measurement[1], measurement[0], 0.0]) / r
    served, = _served_sightlines(composed)
    np.testing.assert_allclose(served[:, 0], [w @ e_r, w @ e_phi, w[2]], atol=1e-6)
    velocity, = _served_velocity(composed, 0)
    np.testing.assert_allclose(velocity, omega * r * served[1, 0], rtol=1e-5)
    assert np.sign(velocity) == w_phi_sign


@pytest.mark.parametrize('leaf,ids_path', [
    ('LENS_R', f'{APERTURE}.r'), ('LENS_Z', f'{APERTURE}.z'), ('LENS_PHI', f'{APERTURE}.phi'),
    ('WAVELENGTH', WAVELENGTH), ('WAVELENGTH', f'{SHIFT}.data'),
])
def test_missing_calibration_leaf_is_no_data(mixed_channels, leaf, ids_path):
    """One chord without the leaf leaves no value for any chord, rather than a wrong or shifted one."""
    del mixed_channels['VERTICAL', 17]          # has no ROT, which NoData would name first
    del mixed_channels['TANGENTIAL', 25]['leaves'][leaf]
    composed, _ = _load([ids_path], mixed_channels)
    assert isinstance(composed[ids_path], NoData)
    assert _leaf('TANGENTIAL', 25, leaf) in str(composed[ids_path])


# -----------------------------------------------------------------------------
# Requirement isolation
# -----------------------------------------------------------------------------

ALL_CHANNELS = [('TANGENTIAL', 1), ('TANGENTIAL', 25), ('VERTICAL', 17), ('VERTICAL', 18)]


@pytest.mark.parametrize('ids_path,path_fn,nodes,leaves,channels', [
    (f'{SHIFT}.data', _node, ['ROT'], ['WAVELENGTH'], ALL_CHANNELS),
    (f'{SHIFT}.error', _node, ['ROT_ERR', 'ROT_ERR_PS'], ['WAVELENGTH'], ALL_CHANNELS),
    (f'{SHIFT}.data_error_upper', _node, ['ROT_ERR'], ['WAVELENGTH'], ALL_CHANNELS),
    (f'{SHIFT}.time', lambda *node: f'dim_of({_node(*node)}, 0)', ['ROT'], [], ALL_CHANNELS),
    (f'{TOR}.data', _node, ['ROTC'], [], ALL_CHANNELS[:2]),
    (f'{TOR}.error', _node, ['ROTC', 'ROT_ERR', 'ROT_ERR_PS'], [], ALL_CHANNELS[:2]),
    (f'{TOR}.data_error_upper', _node, ['ROTC', 'ROT_ERR'], [], ALL_CHANNELS[:2]),
    (f'{TOR}.time', lambda *node: f'dim_of({_node(*node)}, 0)', ['ROTC'], [], ALL_CHANNELS[:2]),
    (f'{APERTURE}.r', _node, [], ['LENS_R'], ALL_CHANNELS),
    (f'{APERTURE}.z', _node, [], ['LENS_Z'], ALL_CHANNELS),
    (f'{APERTURE}.phi', _node, [], ['LENS_PHI'], ALL_CHANNELS),
    (WAVELENGTH, _node, [], ['WAVELENGTH'], ALL_CHANNELS),
])
def test_field_requests_only_its_own_nodes(mixed_channels, ids_path, path_fn, nodes, leaves, channels):
    """The errors of velocity_tor need ROTC to know which chords have a value."""
    _, requested = _load([ids_path], mixed_channels)
    expected = {path_fn(sub, ch, node) for sub, ch in channels for node in nodes}
    expected |= {_leaf(sub, ch, leaf) for sub, ch in channels for leaf in leaves}
    assert {path for path in requested if not path.startswith('getnci')} == expected


# -----------------------------------------------------------------------------
# Against the tree
# -----------------------------------------------------------------------------

@pytest.fixture(scope='module', params=TEST_SHOTS)
def shot(request):
    return request.param


@pytest.fixture(scope='module')
def composed_shot(shot):
    paths = [*GEOMETRY_PATHS, f'{CHANNEL}.identifier', WAVELENGTH]
    paths += [f'{path}.{x}' for path in (SHIFT, TOR) for x in ('data', 'error', 'data_error_upper', 'time')]
    return resolve_and_compose(ImasComposer(), paths, shot)


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_tree_units(shot):
    expected = {_node('TANGENTIAL', 1, node): 'km/s' for node in ('ROT', 'ROTC', 'ROT_ERR', 'ROT_ERR_PS')}
    expected |= {_leaf('TANGENTIAL', 1, 'LENS_R'): 'm', _leaf('TANGENTIAL', 1, 'LENS_Z'): 'm',
                 _leaf('TANGENTIAL', 1, 'LENS_PHI'): 'degrees', _leaf('TANGENTIAL', 1, 'WAVELENGTH'): 'angstroms'}
    requirements = {path: Requirement(f'units_of({path})', shot, 'IONS') for path in expected}
    raw_data = fetch_requirements(list(requirements.values()))
    # some units are stored with a trailing null character
    assert {path: raw_data[req.as_key()].strip('\0 ') for path, req in requirements.items()} == expected


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_shift_matches_the_fitted_line_position(shot, composed_shot):
    """The shift from ROT is the fitted line position LOC, in pixels from the fiducial, times the dispersion.

    So ROT holds no correction, on tangential and vertical chords alike. This route uses neither the
    speed of light nor WAVELENGTH. The tolerance is the shift of C VI 8-7 for 0.1 km/s.
    """
    subsystems = {'T': 'TANGENTIAL', 'V': 'VERTICAL'}
    channels = [(subsystems[name[0]], int(name[1:])) for name in composed_shot[f'{CHANNEL}.identifier']]
    paths = [_node(sub, ch, 'LOC') for sub, ch in channels]
    paths += [_leaf(sub, ch, leaf) for sub, ch in channels for leaf in ('FIDUCUAL', 'DISPERSION', 'ISIGN')]
    requirements = {path: Requirement(path, shot, 'IONS') for path in paths}
    raw_data = fetch_requirements(list(requirements.values()))
    n_compared = 0
    for i, (sub, ch) in enumerate(channels):
        shift = ak.to_numpy(composed_shot[f'{SHIFT}.data'][i, 0, 0])
        if len(shift) == 0:
            continue
        loc = raw_data[requirements[_node(sub, ch, 'LOC')].as_key()]
        fiducial, dispersion, sign = (float(raw_data[requirements[_leaf(sub, ch, leaf)].as_key()])
                                      for leaf in ('FIDUCUAL', 'DISPERSION', 'ISIGN'))
        np.testing.assert_allclose(shift, -sign * (loc - fiducial) * dispersion * 1e-10, rtol=0, atol=1.8e-13,
                                   err_msg=f'{sub} channel {ch}')
        n_compared += len(shift)
    assert n_compared > 0


@pytest.mark.integration
@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('path', [TOR, SHIFT])
def test_error_components_add_up_to_the_total(composed_shot, path):
    """Every value has an error, none is masked, and no sample has ROT_ERR below ROT_ERR_PS, which would raise."""
    data, error, total = (composed_shot[f'{path}.{x}'] for x in ('data', 'error', 'data_error_upper'))
    n_samples = ak.to_list(ak.num(data, axis=-1))
    assert ak.sum(n_samples) > 0
    assert ak.to_list(ak.num(total, axis=-1)) == n_samples
    assert ak.to_list(ak.num(error[..., 0, :], axis=-1)) == n_samples
    assert ak.to_list(ak.num(composed_shot[f'{path}.time'], axis=-1)) == n_samples
    assert np.all(np.isfinite(ak.to_numpy(ak.flatten(error, axis=None))))
    np.testing.assert_allclose(np.sqrt(ak.to_numpy(ak.flatten(ak.sum(error**2, axis=-2), axis=None))),
                               ak.to_numpy(ak.flatten(total, axis=None)))


@pytest.mark.integration
@pytest.mark.requires_mdsplus
def test_rotc_has_the_sign_of_the_deprojected_rot(composed_shot):
    """ROTC and ROT / w_phi agree in direction, so aperture and position have the sign convention of the tree.

    They differ by the corrections in ROTC, so only samples above 30 km/s are compared.
    """
    n_compared = 0
    for i, sightline in enumerate(_served_sightlines(composed_shot)):
        rotc = ak.to_numpy(composed_shot[f'{TOR}.data'][i, 0])
        if len(rotc) == 0:
            continue
        deprojected = _served_velocity(composed_shot, i) / sightline[1]
        fast = np.abs(deprojected) > 3.0e4
        np.testing.assert_array_equal(np.sign(rotc[fast]), np.sign(deprojected[fast]), err_msg=f'channel {i}')
        n_compared += np.count_nonzero(fast)
    assert n_compared > 0
