"""
Tests for the channels of thomson_scattering: the subsystem in channel.name, and that every
channel field lists the same channels in the same order.

The offline tests run the composer against synthetic MDSplus data, with the expected values
written out by hand from the synthetic inputs rather than produced by the mapper. The
requires_mdsplus tests check real shots.
"""
import awkward as ak
import numpy as np
import pytest

from imas_composer import ImasComposer, NoData
from imas_composer.fetchers import simple_load

SHOT = 200000
CALIBRATION_SHOT = 170000
NAME_PATH = 'thomson_scattering.channel.name'
CHANNEL_PATHS = [
    'thomson_scattering.channel.name',
    'thomson_scattering.channel.identifier',
    'thomson_scattering.channel.position.r',
    'thomson_scattering.channel.position.z',
    'thomson_scattering.channel.position.phi',
    'thomson_scattering.channel.n_e.time',
    'thomson_scattering.channel.n_e.data',
    'thomson_scattering.channel.n_e.data_error_upper',
]
ELECTRONS = 'ELECTRONS'


def _synthetic_mds_data(shot: int) -> dict:
    """
    Synthetic content of the ELECTRONS and TSCAL trees for one shot.

    Tangential: 3 channels on lens 0, the last one at R > 2.2 m, 2 time samples.
    Divertor: no channels.
    Core: 4 channels, two on lens 1 followed by two on lens -1, 3 time samples.
    Channel k of a system has density 10 * (k + 1) + sample, so every row says which channel it is.
    """
    hwmap_core = np.zeros((4, 4), dtype=int)
    hwmap_core[:, 2] = [1, 1, -1, -1]
    data = {
        ('.ts.BLESSED.header.calib_nums', shot, ELECTRONS): np.array([CALIBRATION_SHOT, 0]),
        ('.TANGENTIAL.hwmapints', CALIBRATION_SHOT, 'TSCAL'): np.zeros((3, 4), dtype=int),
        ('.DIVERTOR.hwmapints', CALIBRATION_SHOT, 'TSCAL'): np.zeros((1, 4), dtype=int),
        ('.CORE.hwmapints', CALIBRATION_SHOT, 'TSCAL'): hwmap_core,
    }
    systems = {
        'TANGENTIAL': {'R': [1.5, 1.9, 2.25], 'Z': [0.0, 0.1, 0.2], 'PHI': [90.0, 90.0, 90.0],
                       'TIME': [100.0, 200.0]},
        'DIVERTOR': {'R': [], 'Z': [], 'PHI': [], 'TIME': []},
        'CORE': {'R': [1.94] * 4, 'Z': [0.5, 0.6, 0.7, 0.8], 'PHI': [180.0] * 4,
                 'TIME': [100.0, 200.0, 300.0]},
    }
    for system, values in systems.items():
        for node, value in values.items():
            data[(f'.TS.BLESSED.{system}:{node}', shot, ELECTRONS)] = np.array(value)
        n_channels, n_time = len(values['R']), len(values['TIME'])
        density = 10.0 * (np.arange(n_channels)[:, None] + 1) + np.arange(n_time)[None, :]
        data[(f'.TS.BLESSED.{system}:DENSITY', shot, ELECTRONS)] = density
        data[(f'.TS.BLESSED.{system}:DENSITY_E', shot, ELECTRONS)] = density / 10.0
    return data


def _compose(paths, mds_data, shot: int = SHOT) -> dict:
    """Resolve and compose paths; a requirement missing from the synthetic trees raises KeyError."""
    composer = ImasComposer()
    raw_data = {}
    for _ in range(10):
        status, requirements = composer.resolve(paths, shot, raw_data)
        if all(status.values()):
            break
        for requirement in requirements:
            raw_data[requirement.as_key()] = mds_data[requirement.as_key()]
    else:
        pytest.fail(f'Could not resolve {paths} for shot {shot}')
    return composer.compose(paths, shot, raw_data)


def _as_list(value):
    return ak.to_list(value) if isinstance(value, ak.Array) else value.tolist()


def test_name_is_the_subsystem():
    """System and lens, with _wide for the channel at R > 2.2 m; the empty divertor has no channels."""
    assert _compose([NAME_PATH], _synthetic_mds_data(SHOT))[NAME_PATH].tolist() == [
        'tangential_r+0', 'tangential_r+0', 'tangential_r+0_wide',
        'core_r+1', 'core_r+1', 'core_r-1', 'core_r-1',
    ]


def test_every_channel_field_lists_the_same_channels():
    """Channel k of every field is row k of its system's arrays."""
    composed = {path: _as_list(value) for path, value in _compose(CHANNEL_PATHS, _synthetic_mds_data(SHOT)).items()}

    assert composed['thomson_scattering.channel.identifier'] == ['T00', 'T01', 'T02', 'C00', 'C01', 'C02', 'C03']
    assert composed['thomson_scattering.channel.position.r'] == [1.5, 1.9, 2.25, 1.94, 1.94, 1.94, 1.94]
    assert composed['thomson_scattering.channel.position.z'] == [0.0, 0.1, 0.2, 0.5, 0.6, 0.7, 0.8]
    assert composed['thomson_scattering.channel.position.phi'] == pytest.approx(
        [-np.pi / 2] * 3 + [-np.pi] * 4)
    assert composed['thomson_scattering.channel.n_e.time'] == [[0.1, 0.2]] * 3 + [[0.1, 0.2, 0.3]] * 4
    assert composed['thomson_scattering.channel.n_e.data'] == [
        [10.0, 11.0], [20.0, 21.0], [30.0, 31.0],
        [10.0, 11.0, 12.0], [20.0, 21.0, 22.0], [30.0, 31.0, 32.0], [40.0, 41.0, 42.0],
    ]
    assert composed['thomson_scattering.channel.n_e.data_error_upper'] == [
        [1.0, 1.1], [2.0, 2.1], [3.0, 3.1],
        [1.0, 1.1, 1.2], [2.0, 2.1, 2.2], [3.0, 3.1, 3.2], [4.0, 4.1, 4.2],
    ]


@pytest.mark.parametrize('node,value,path,match', [
    ('DENSITY', np.ones((3, 3)), 'thomson_scattering.channel.n_e.data', r'shape \(3, 3\) for the 4 channels'),
    ('DENSITY_E', np.ones((5, 3)), 'thomson_scattering.channel.n_e.data_error_upper',
     r'shape \(5, 3\) for the 4 channels'),
    ('DENSITY', np.ones((4, 2)), 'thomson_scattering.channel.n_e.data', 'TIME of CORE has 3'),
    ('Z', np.zeros(3), 'thomson_scattering.channel.position.z', '3 values for the 4 channels'),
    ('PHI', np.zeros(5), 'thomson_scattering.channel.position.phi', '5 values for the 4 channels'),
])
def test_a_system_array_that_does_not_fit_its_channels_is_an_error(node, value, path, match):
    """CORE has 4 channels in R; any CORE array with another channel or sample count would shift channels."""
    mds_data = _synthetic_mds_data(SHOT)
    mds_data[(f'.TS.BLESSED.CORE:{node}', SHOT, ELECTRONS)] = value

    with pytest.raises(ValueError, match=match):
        _compose([path], mds_data)


@pytest.mark.parametrize('node,path', [
    ('DENSITY', 'thomson_scattering.channel.n_e.data'),
    ('DENSITY_E', 'thomson_scattering.channel.n_e.data_error_upper'),
    ('TIME', 'thomson_scattering.channel.n_e.time'),
])
def test_missing_measurement_of_an_active_system_leaves_its_channels_empty(node, path):
    """The tangential channels keep their places; the core channels are there, without data."""
    mds_data = _synthetic_mds_data(SHOT)
    mds_data[(f'.TS.BLESSED.CORE:{node}', SHOT, ELECTRONS)] = NoData('no data')

    composed = _as_list(_compose([path], mds_data)[path])

    assert len(composed) == 7
    assert all(len(channel) > 0 for channel in composed[:3])
    assert composed[3:] == [[]] * 4


def test_zero_error_is_inf_and_the_fetched_array_is_unchanged():
    mds_data = _synthetic_mds_data(SHOT)
    error = np.array([[0.0, 1.0, 2.0]] * 4)
    mds_data[('.TS.BLESSED.CORE:DENSITY_E', SHOT, ELECTRONS)] = error
    path = 'thomson_scattering.channel.n_e.data_error_upper'

    composed = _as_list(_compose([path], mds_data)[path])

    assert composed[3:] == [[np.inf, 1.0, 2.0]] * 4
    assert error.tolist() == [[0.0, 1.0, 2.0]] * 4


def test_a_single_channel_system_stored_as_one_row():
    """MDSplus returns a one-channel system's DENSITY as a 1-D array."""
    mds_data = _synthetic_mds_data(SHOT)
    for node, value in {'R': [1.7], 'Z': [-1.2], 'PHI': [90.0], 'TIME': [100.0, 200.0],
                        'DENSITY': [5.0, 6.0], 'DENSITY_E': [0.5, 0.6]}.items():
        mds_data[(f'.TS.BLESSED.DIVERTOR:{node}', SHOT, ELECTRONS)] = np.array(value)

    composed = _compose(['thomson_scattering.channel.identifier', 'thomson_scattering.channel.n_e.data'], mds_data)

    assert composed['thomson_scattering.channel.identifier'].tolist()[3] == 'D00'
    assert ak.to_list(composed['thomson_scattering.channel.n_e.data'])[3] == [5.0, 6.0]


@pytest.mark.requires_mdsplus
def test_subsystems_of_a_real_shot():
    """202161 has both core lenses, two divertor lenses and the tangential system."""
    out = simple_load([NAME_PATH, 'thomson_scattering.channel.position.r'], 202161)
    names = out[NAME_PATH]
    radius = np.asarray(out['thomson_scattering.channel.position.r'], dtype=float)

    assert set(names) == {'core_r+0', 'core_r+1', 'divertor_r+1', 'divertor_r-1', 'tangential_r+0'}
    assert all(name.endswith('_wide') == (r > 2.2) for name, r in zip(names, radius))


@pytest.mark.requires_mdsplus
@pytest.mark.parametrize('shot', [202161, 190000, 185000])
def test_channel_fields_agree_on_real_shots(shot):
    """Same channel count everywhere, name and identifier of one system, data on its own time base."""
    paths = CHANNEL_PATHS + ['thomson_scattering.channel.t_e.data', 'thomson_scattering.channel.t_e.time']
    out = simple_load(paths, shot)

    assert len({len(out[path]) for path in paths}) == 1
    for identifier, name in zip(out['thomson_scattering.channel.identifier'], out[NAME_PATH]):
        assert name[0].upper() == identifier[0], (identifier, name)
    for measurement in ('n_e', 't_e'):
        data = ak.to_list(out[f'thomson_scattering.channel.{measurement}.data'])
        time = ak.to_list(out[f'thomson_scattering.channel.{measurement}.time'])
        assert [len(row) for row in data] == [len(row) for row in time]
